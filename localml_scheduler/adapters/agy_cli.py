"""Fail-closed text/JSON response boundary for headless Antigravity CLI (`agy`)."""

from __future__ import annotations

from dataclasses import dataclass
import hmac
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import jsonschema

from localml_scheduler.adapters.codex_cli import _has_nonfinite_number


AGY_MODEL_ID = "gemini-4-hydrogen-medium"
DEFAULT_AGY_BIN = Path("/data3/yufan/SwiftMLE/.cache/bin/agy")
_ALLOWED_STEP_TYPES = frozenset({"user_input", "agent_response", "thought", "checkpoint"})
_ALLOWED_HOST_ENV = frozenset({
    "PATH", "HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "TERM",
    "SSL_CERT_FILE", "SSL_CERT_DIR", "HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY",
    "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_CACHE_HOME",
})
_DEFAULT_MAX_CONCURRENCY = max(1, int(os.environ.get("AGY_MAX_CONCURRENCY", "5")))
_HOST_SEMAPHORE = threading.BoundedSemaphore(_DEFAULT_MAX_CONCURRENCY)
_STRICT_SETTINGS_JSON = json.dumps({
    "agentMode": "",
    "toolPermission": "strict",
    "permissions": {
        "deny": [
            "read_file(*)",
            "write_file(*)",
            "command(*)",
            "read_url(*)",
            "execute_url(*)",
            "download_url(*)",
            "mcp(*)",
        ]
    },
})


class AgyInvocationError(RuntimeError):
    """The Antigravity CLI model call did not produce a valid prompt-only response."""


@dataclass(frozen=True)
class AgyResult:
    """Validated result returned by a prompt-only `agy` invocation."""

    text: str
    data: dict | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    duration_seconds: float = 0.0


def _resolve_agy_bin() -> Path:
    configured = os.environ.get("AGY_CLI_BIN", "").strip()
    if configured:
        candidate = Path(configured)
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
        raise AgyInvocationError(f"Configured AGY_CLI_BIN is not executable: {configured}")
    if DEFAULT_AGY_BIN.is_file() and os.access(DEFAULT_AGY_BIN, os.X_OK):
        return DEFAULT_AGY_BIN
    found = shutil.which("agy")
    if found:
        return Path(found)
    raise AgyInvocationError("Antigravity CLI binary `agy` not found")


def _verify_prompt_only_trace(stdout: str, *, expected_model: str, allow_finish: bool) -> dict:
    """Reject tool calls or model mismatches in `agy --output-format stream-json`."""
    allowed_steps = _ALLOWED_STEP_TYPES | ({"finish"} if allow_finish else set())
    saw_model = None
    result_payload: dict | None = None
    for line in stdout.splitlines():
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError as exc:
            raise AgyInvocationError("Antigravity CLI returned an invalid event trace") from exc
        if not isinstance(event, dict) or not isinstance(event.get("event"), str):
            raise AgyInvocationError("Antigravity CLI returned an invalid event trace")
        kind = event["event"]
        if kind == "init":
            init_obj = event.get("init")
            if isinstance(init_obj, dict):
                saw_model = init_obj.get("model")
        elif kind == "step_update":
            step = event.get("step_update")
            if not isinstance(step, dict) or step.get("step_type") not in allowed_steps:
                raise AgyInvocationError(
                    f"Antigravity CLI used disallowed step activity: {step.get('step_type') if isinstance(step, dict) else None}"
                )
        elif kind == "result":
            res = event.get("result")
            if not isinstance(res, dict):
                raise AgyInvocationError("Antigravity CLI returned malformed result event")
            result_payload = res

    if saw_model != expected_model:
        raise AgyInvocationError(f"Antigravity CLI ran unexpected model {saw_model!r} != {expected_model!r}")
    if result_payload is None:
        raise AgyInvocationError("Antigravity CLI returned no terminal result event")
    if result_payload.get("status") != "SUCCESS":
        err = result_payload.get("error") or result_payload.get("status")
        raise AgyInvocationError(f"Antigravity CLI did not succeed: {err}")
    return result_payload


def _validate_structured(payload: object, schema: dict) -> dict:
    if not isinstance(payload, dict) or _has_nonfinite_number(payload):
        raise AgyInvocationError("Antigravity CLI structured output must be a finite JSON object")
    try:
        jsonschema.validate(payload, schema)
    except jsonschema.ValidationError as exc:
        raise AgyInvocationError("Antigravity CLI structured output failed schema validation") from exc
    return payload


def _parse_loopback_relay(address: str) -> int:
    try:
        parsed = urlsplit(address)
        port = parsed.port
    except ValueError as exc:
        raise AgyInvocationError("AGY relay must use a loopback URL") from exc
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
        raise AgyInvocationError("AGY relay must use a loopback URL")
    return port


def _run_agy_relay(prompt: str, *, schema: dict | None, timeout_seconds: int) -> AgyResult:
    """Call a credential-bearing host relay from an isolated baseline container."""
    if os.geteuid() == 0:
        raise AgyInvocationError("AGY relay clients must run as a non-root account")
    address = os.environ.get("AGY_RELAY_URL", "")
    port = _parse_loopback_relay(address)
    token = os.environ.get("AGY_RELAY_TOKEN", "")
    if not token:
        raise AgyInvocationError("AGY_RELAY_TOKEN is required")

    body = json.dumps({"prompt": prompt, "schema": schema}, allow_nan=False).encode("utf-8")
    request = Request(
        f"http://127.0.0.1:{port}/v1/agy",
        data=body,
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        method="POST",
    )
    deadline = time.monotonic() + timeout_seconds
    data = None
    for attempt in range(5):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise AgyInvocationError("AGY relay invocation timed out")
        try:
            with urlopen(request, timeout=remaining) as response:
                data = json.load(response)
            break
        except HTTPError as exc:
            exc.close()
            if exc.code != 502 or attempt == 4:
                raise AgyInvocationError(f"AGY relay failed with HTTP {exc.code}") from exc
            time.sleep(min(2 ** attempt, max(0, deadline - time.monotonic())))
        except URLError as exc:
            if not isinstance(exc.reason, ConnectionRefusedError) or attempt == 4:
                raise AgyInvocationError("AGY relay invocation failed") from exc
            time.sleep(min(2 ** attempt, max(0, deadline - time.monotonic())))
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            raise AgyInvocationError("AGY relay invocation failed") from exc

    if not isinstance(data, dict):
        raise AgyInvocationError("AGY relay returned an invalid payload")
    text = data.get("text")
    structured = data.get("data")
    if schema is not None:
        validated = _validate_structured(structured, schema)
        out_text = text.strip() if isinstance(text, str) and text.strip() else json.dumps(validated)
        return AgyResult(
            text=out_text,
            data=validated,
            input_tokens=int(data.get("input_tokens") or 0),
            output_tokens=int(data.get("output_tokens") or 0),
            duration_seconds=float(data.get("duration_seconds") or 0.0),
        )
    if not isinstance(text, str) or not text.strip() or structured is not None:
        raise AgyInvocationError("AGY relay returned an invalid response")
    return AgyResult(
        text=text,
        data=None,
        input_tokens=int(data.get("input_tokens") or 0),
        output_tokens=int(data.get("output_tokens") or 0),
        duration_seconds=float(data.get("duration_seconds") or 0.0),
    )


def run_agy_trusted(
    prompt: str,
    *,
    schema: dict | None = None,
    model: str = AGY_MODEL_ID,
    timeout_seconds: int = 1200,
) -> AgyResult:
    """Invoke headless `agy` in an isolated empty directory with prompt-only verification."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise AgyInvocationError("Prompt must be a non-empty string")
    agy_bin = _resolve_agy_bin()
    clean_env = {k: v for k, v in os.environ.items() if k in _ALLOWED_HOST_ENV}
    stdin_payload = json.dumps({"event": "user", "message": {"content": prompt}}, allow_nan=False) + "\n"

    with _HOST_SEMAPHORE, tempfile.TemporaryDirectory(prefix="agy-prompt-") as temp_dir:
        command = [
            str(agy_bin),
            "--input-format", "stream-json",
            "--output-format", "stream-json",
            "--model", model,
            "--disable-slash-commands",
            "--settings", _STRICT_SETTINGS_JSON,
            "--print-timeout", f"{int(timeout_seconds)}s",
        ]
        if schema is not None:
            schema_file = Path(temp_dir) / "schema.json"
            schema_file.write_text(json.dumps(schema, allow_nan=False), encoding="utf-8")
            command.extend(["--json-schema", str(schema_file)])
        try:
            completed = subprocess.run(
                command,
                input=stdin_payload,
                text=True,
                capture_output=True,
                cwd=temp_dir,
                env=clean_env,
                timeout=timeout_seconds + 30,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise AgyInvocationError("Antigravity CLI invocation failed") from exc

    if completed.returncode != 0:
        msg = (completed.stderr or completed.stdout or "").strip()[:400]
        raise AgyInvocationError(f"Antigravity CLI exited with status {completed.returncode}: {msg}")

    result = _verify_prompt_only_trace(
        completed.stdout, expected_model=model, allow_finish=(schema is not None)
    )
    usage = result.get("usage") if isinstance(result.get("usage"), dict) else {}
    in_tok = int(usage.get("input_tokens") or 0)
    out_tok = int(usage.get("output_tokens") or 0)
    dur = float(result.get("duration_seconds") or 0.0)
    raw_text = (result.get("response") or "").strip()

    if schema is None:
        if not raw_text:
            raise AgyInvocationError("Antigravity CLI returned an empty response")
        return AgyResult(text=raw_text, data=None, input_tokens=in_tok, output_tokens=out_tok, duration_seconds=dur)

    structured = result.get("structured_output")
    if structured is None and raw_text:
        try:
            structured = json.loads(raw_text)
        except json.JSONDecodeError:
            structured = None
    validated = _validate_structured(structured, schema)
    return AgyResult(
        text=raw_text or json.dumps(validated),
        data=validated,
        input_tokens=in_tok,
        output_tokens=out_tok,
        duration_seconds=dur,
    )


def run_agy(
    prompt: str,
    *,
    schema: dict | None = None,
    cwd: Path | None = None,
    timeout_seconds: int = 1200,
) -> AgyResult:
    """Dispatch `gemini-4-hydrogen-medium` calls via loopback relay (or explicit host mode)."""
    del cwd
    if os.environ.get("AGY_RELAY_URL"):
        return _run_agy_relay(prompt, schema=schema, timeout_seconds=timeout_seconds)
    if os.environ.get("AGY_ALLOW_DIRECT") == "1":
        return run_agy_trusted(prompt, schema=schema, timeout_seconds=timeout_seconds)
    raise AgyInvocationError("AGY_RELAY_URL is required inside experiment environments")
