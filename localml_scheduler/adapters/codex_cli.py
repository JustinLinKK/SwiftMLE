"""Fail-closed text/JSON response boundary for the authenticated Codex CLI."""

from __future__ import annotations

from dataclasses import dataclass
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import pwd
import subprocess
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import jsonschema


class CodexInvocationError(RuntimeError):
    """The Codex model call did not produce a valid response."""


@dataclass(frozen=True)
class CodexResult:
    text: str
    data: dict | None = None


def _has_dynamic_object_keys(value: object) -> bool:
    if isinstance(value, dict):
        if isinstance(value.get("additionalProperties"), dict):
            return True
        return any(_has_dynamic_object_keys(child) for child in value.values())
    if isinstance(value, list):
        return any(_has_dynamic_object_keys(child) for child in value)
    return False


def _strict_output_schema(schema: dict) -> dict | None:
    """Close fixed object shapes; return None for objects strict mode cannot express."""
    if _has_dynamic_object_keys(schema):
        return None
    tightened = deepcopy(schema)

    def close(value: object) -> bool:
        if isinstance(value, list):
            return all(close(child) for child in value)
        if not isinstance(value, dict):
            return True
        if value.get("type") == "object":
            properties = value.get("properties", {})
            if not isinstance(properties, dict) or set(value.get("required", [])) != set(properties):
                return False
            value["additionalProperties"] = False
        return all(close(child) for child in value.values())

    return tightened if close(tightened) else None


def _verify_prompt_only_trace(stdout: str) -> None:
    """Reject non-model items: a Codex tool call would alter the experiment."""
    completed = False
    started = False
    saw_answer = False
    saw_missing_code_mode_host = False
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError as exc:
            raise CodexInvocationError("Codex CLI returned an invalid event trace") from exc
        if not isinstance(event, dict) or not isinstance(event.get("type"), str):
            raise CodexInvocationError("Codex CLI returned an invalid event trace")
        kind = event["type"]
        if kind in {"turn.failed", "error"}:
            raise CodexInvocationError("Codex CLI reported a failed turn")
        if kind == "turn.started":
            started = True
        if kind == "turn.completed":
            completed = True
        if kind.startswith("item."):
            item = event.get("item")
            if not isinstance(item, dict):
                raise CodexInvocationError("Codex CLI used tool activity outside the prompt-only contract")
            message = item.get("message")
            if (
                kind == "item.completed"
                and item.get("type") == "error"
                and not started
                and not saw_missing_code_mode_host
                and isinstance(message, str)
                and message.startswith("Code Mode is unavailable because failed to spawn code-mode host ")
                and message.endswith(
                    ": host executable was not found. Code mode will fail closed; "
                    "enable `features.code_mode_host` and install `codex-code-mode-host`."
                )
            ):
                saw_missing_code_mode_host = True
                continue
            if item.get("type") == "agent_message" and kind == "item.completed":
                saw_answer = True
            if item.get("type") not in {"reasoning", "agent_message"}:
                raise CodexInvocationError("Codex CLI used tool activity outside the prompt-only contract")
    if not completed:
        raise CodexInvocationError("Codex CLI returned an incomplete event trace")
    if saw_missing_code_mode_host and not saw_answer:
        raise CodexInvocationError("Codex CLI returned no model answer after the startup diagnostic")


def _has_nonfinite_number(value: object) -> bool:
    if isinstance(value, float):
        return not math.isfinite(value)
    if isinstance(value, dict):
        return any(_has_nonfinite_number(child) for child in value.values())
    if isinstance(value, list):
        return any(_has_nonfinite_number(child) for child in value)
    return False


def _run_codex_relay(
    prompt: str, *, schema: dict | None, cwd: Path, timeout_seconds: int
) -> CodexResult:
    """Call a credential-bearing sidecar from an unprivileged baseline container."""
    if os.environ.get("CODEX_HOME"):
        raise CodexInvocationError("Codex relay clients must not have co-located credentials")
    if os.geteuid() == 0:
        raise CodexInvocationError("Codex relay clients must run as a non-root account")
    if not Path(cwd).is_dir():
        raise CodexInvocationError("Codex working directory does not exist")
    address = os.environ.get("CODEX_RELAY_URL", "")
    try:
        parsed = urlsplit(address)
        port = parsed.port
    except ValueError as exc:
        raise CodexInvocationError("Codex relay must use a loopback URL") from exc
    if (
        parsed.scheme != "http"
        or parsed.hostname != "127.0.0.1"
        or port is None
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path not in {"", "/"}
        or parsed.query
        or parsed.fragment
    ):
        raise CodexInvocationError("Codex relay must use a loopback URL")
    token = os.environ.get("CODEX_RELAY_TOKEN", "")
    if not token:
        raise CodexInvocationError("Codex relay token is required")
    body = json.dumps({"prompt": prompt, "schema": schema}, allow_nan=False).encode("utf-8")
    request = Request(
        f"http://127.0.0.1:{port}/v1/codex",
        data=body,
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        method="POST",
    )
    deadline = time.monotonic() + timeout_seconds
    for attempt in range(5):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise CodexInvocationError("Codex relay invocation timed out")
        try:
            with urlopen(request, timeout=remaining) as response:
                data = json.load(response)
            break
        except HTTPError as exc:
            exc.close()
            if exc.code != 502 or attempt == 4:
                raise CodexInvocationError("Codex relay invocation failed") from exc
            time.sleep(min(2 ** attempt, max(0, deadline - time.monotonic())))
        except URLError as exc:
            if not isinstance(exc.reason, ConnectionRefusedError) or attempt == 4:
                raise CodexInvocationError("Codex relay invocation failed") from exc
            time.sleep(min(2 ** attempt, max(0, deadline - time.monotonic())))
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            raise CodexInvocationError("Codex relay invocation failed") from exc
    if not isinstance(data, dict) or not isinstance(data.get("text"), str) or not data["text"].strip():
        raise CodexInvocationError("Codex relay returned an invalid response")
    structured = data.get("data")
    if schema is not None:
        if not isinstance(structured, dict) or _has_nonfinite_number(structured):
            raise CodexInvocationError("Codex relay returned invalid structured output")
        try:
            jsonschema.validate(structured, schema)
        except jsonschema.ValidationError as exc:
            raise CodexInvocationError("Codex relay returned invalid structured output") from exc
    elif structured is not None:
        raise CodexInvocationError("Codex relay returned unexpected structured output")
    return CodexResult(text=data["text"], data=structured)


def run_codex(
    prompt: str,
    *,
    schema: dict | None = None,
    cwd: Path,
    timeout_seconds: int = 1200,
) -> CodexResult:
    """Return the final GPT-6 Luna Medium message, optionally as validated JSON."""
    if os.environ.get("CODEX_RELAY_URL"):
        return _run_codex_relay(prompt, schema=schema, cwd=cwd, timeout_seconds=timeout_seconds)
    codex_home = os.environ.get("CODEX_HOME")
    if not codex_home or not Path(codex_home).is_dir():
        raise CodexInvocationError("A private, existing CODEX_HOME is required")
    candidate_user = os.environ.get("LIGHTNING_CANDIDATE_USER", "").strip()
    if not candidate_user:
        raise CodexInvocationError("A distinct candidate account must be configured")
    plugins = {name.strip().lower() for name in os.environ.get("LIGHTNING_PLUGINS", "").split(",")}
    if "scheduler" not in plugins:
        raise CodexInvocationError("The scheduler plugin is required to isolate GPT-6 candidates")
    try:
        candidate_uid = pwd.getpwnam(candidate_user).pw_uid
    except KeyError as exc:
        raise CodexInvocationError("Configured candidate account does not exist") from exc
    if candidate_uid in {0, os.getuid()}:
        raise CodexInvocationError("A distinct candidate account must be non-root")
    return run_codex_trusted(prompt, schema=schema, cwd=cwd, timeout_seconds=timeout_seconds)


def run_codex_trusted(
    prompt: str,
    *,
    schema: dict | None = None,
    cwd: Path,
    timeout_seconds: int = 1200,
) -> CodexResult:
    """Invoke Codex only inside a trusted, credential-bearing sidecar."""
    codex_home = os.environ.get("CODEX_HOME")
    if not codex_home or not Path(codex_home).is_dir():
        raise CodexInvocationError("A private, existing CODEX_HOME is required")
    workdir = Path(cwd)
    if not workdir.is_dir():
        raise CodexInvocationError("Codex working directory does not exist")

    allowed_env = {
        key: value
        for key, value in os.environ.items()
        if key in {"PATH", "HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "TERM", "CODEX_HOME", "SSL_CERT_FILE", "SSL_CERT_DIR", "HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY"}
    }
    cli_schema = _strict_output_schema(schema) if schema is not None else None
    with tempfile.TemporaryDirectory(prefix="codex-response-", dir=workdir) as temp_dir:
        output = Path(temp_dir) / "final.txt"
        command = [
            "codex", "--no-daemon", "exec", "--model", "gpt-6-luna", "--sandbox", "read-only",
            "--ephemeral", "--ignore-user-config", "--skip-git-repo-check", "--json",
            "--disable", "shell_tool", "--disable", "browser_use",
            "--disable", "computer_use", "--disable", "apps",
            "--disable", "plugins", "--disable", "image_generation",
            "--config", "model_reasoning_effort=medium",
            "--output-last-message", str(output),
        ]
        if schema is not None and cli_schema is None:
            prompt += "\n\nReturn only a JSON object matching this JSON Schema:\n" + json.dumps(schema)
        elif cli_schema is not None:
            schema_file = Path(temp_dir) / "schema.json"
            schema_file.write_text(json.dumps(cli_schema), encoding="utf-8")
            command += ["--output-schema", str(schema_file)]
        command.append("-")
        try:
            completed = subprocess.run(
                command,
                input=prompt,
                text=True,
                capture_output=True,
                cwd=workdir,
                env=allowed_env,
                timeout=timeout_seconds,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise CodexInvocationError("Codex CLI invocation failed") from exc
        if completed.returncode != 0:
            raise CodexInvocationError(f"Codex CLI exited with status {completed.returncode}")
        _verify_prompt_only_trace(completed.stdout)
        if not output.is_file():
            raise CodexInvocationError("Codex CLI did not write a final message")
        text = output.read_text(encoding="utf-8").strip()
        if not text:
            raise CodexInvocationError("Codex CLI returned an empty final message")
        if schema is None:
            return CodexResult(text=text)
        try:
            data = json.loads(text)
            if _has_nonfinite_number(data):
                raise ValueError("non-finite number")
            jsonschema.validate(data, cli_schema or schema)
        except (json.JSONDecodeError, jsonschema.ValidationError, ValueError) as exc:
            raise CodexInvocationError("Codex CLI returned invalid structured output") from exc
        if not isinstance(data, dict):
            raise CodexInvocationError("Codex CLI structured output must be a JSON object")
        return CodexResult(text=text, data=data)
