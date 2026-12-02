"""Detach a guarded ABA baseline without exposing its relay token in argv or env."""

from __future__ import annotations

import os
from pathlib import Path
import re
import resource
import sys
from collections.abc import Mapping, Sequence
from importlib import metadata

from .aba_deepseek_mlevolve_launch import build_launch as build_mlevolve_deepseek_launch
from .aba_deepseek_mlmaster_launch import build_launch as build_petfinder_deepseek_launch
from .aba_nlp_gpt_mlmaster_launch import build_launch as build_nlp_launch
from .aba_nlp_gpt_mlevolve_launch import build_launch as build_nlp_mlevolve_launch
from .aba_audio_gpt_mlmaster_launch import build_launch as build_audio_launch
from .aba_audio_gpt_mlevolve_launch import build_launch as build_audio_mlevolve_launch


def build_launch_for_run(project: Path, run_id: str):
    if "_mlevolve_deepseek_baseline_" in run_id:
        return build_mlevolve_deepseek_launch(project, run_id)
    if run_id.startswith(("jigsaw_", "chaii_", "insults_")) and "_mlevolve_gpt6_baseline_" in run_id:
        return build_nlp_mlevolve_launch(project, run_id)
    if run_id.startswith(("jigsaw_", "chaii_", "insults_")) and "_gpt6_baseline_" in run_id:
        return build_nlp_launch(project, run_id)
    if run_id.startswith(("seti_", "freesound_")) and "_mlevolve_gpt6_baseline_" in run_id:
        return build_audio_mlevolve_launch(project, run_id)
    if run_id.startswith(("seti_", "freesound_")) and "_gpt6_baseline_" in run_id:
        return build_audio_launch(project, run_id)
    return build_petfinder_deepseek_launch(project, run_id)


def agent_script_for_run(run_id: str) -> str:
    if "_mlevolve_deepseek_baseline_" in run_id or "_mlevolve_gpt6_baseline_" in run_id:
        return "Agent/MLEvolve/run.py"
    return "Agent/ML-Master/main_mcts.py"


def _verify_pinned_package(requirements: Path, filename: str, package: str, agent: str) -> None:
    prefix = f"{package}=="
    pins = [
        line.removeprefix(prefix).strip()
        for line in (requirements / filename).read_text().splitlines()
        if line.startswith(prefix)
    ]
    if len(pins) != 1:
        raise RuntimeError(f"expected exactly one {package} pin in {filename}")
    expected = pins[0]
    try:
        actual = metadata.version(package)
    except metadata.PackageNotFoundError:
        actual = None
    if actual != expected:
        raise RuntimeError(
            f"{agent} requires {package}=={expected} before launch; "
            f"installed version: {actual or 'missing'}"
        )


def verify_mlevolve_runtime(project: Path, run_id: str) -> None:
    """Fail before creating a controller if its declared runtime packages are absent."""
    if agent_script_for_run(run_id) != "Agent/MLEvolve/run.py":
        return
    requirements = project / "Agent/MLEvolve"
    for filename, package in (
        ("requirements_ml.txt", "datasets"),
        ("requirements_ml.txt", "sentencepiece"),
        ("requirements_domain.txt", "rank-bm25"),
        ("requirements_base.txt", "pyarrow"),
        ("requirements_base.txt", "fsspec"),
    ):
        _verify_pinned_package(requirements, filename, package, "MLEvolve")


def verify_mlmaster_runtime(project: Path, run_id: str) -> None:
    """Check the ML-Master tokenizer dependency before launching its controller."""
    if agent_script_for_run(run_id) != "Agent/ML-Master/main_mcts.py":
        return
    _verify_pinned_package(project / "Agent/ML-Master", "requirements.txt", "sentencepiece", "ML-Master")


def launch_detached(
    token: bytes, command: Sequence[str], extra_environment: Mapping[str, str], log_path: Path
) -> int:
    """Send a scoped token through an anonymous pipe to one detached child."""
    if not re.fullmatch(rb"[0-9a-f]{64}\n?", token):
        raise ValueError("relay token must be 64 lowercase hexadecimal characters")
    if not command or "CODEX_RELAY_TOKEN" in extra_environment:
        raise ValueError("a command without an environment token is required")
    if not log_path.is_absolute() or not log_path.parent.is_dir():
        raise ValueError("log parent must be an existing absolute directory")

    read_fd, write_fd = os.pipe()
    try:
        pid = os.fork()
    except BaseException:
        os.close(read_fd)
        os.close(write_fd)
        raise
    if pid:
        os.close(read_fd)
        try:
            payload = token if token.endswith(b"\n") else token + b"\n"
            while payload:
                payload = payload[os.write(write_fd, payload):]
        finally:
            os.close(write_fd)
        return pid

    try:
        os.close(write_fd)
        os.setsid()
        log_fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        os.dup2(read_fd, 0)
        os.dup2(log_fd, 1)
        os.dup2(log_fd, 2)
        soft_limit = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
        os.closerange(3, min(soft_limit, 65536))
        environment = os.environ.copy()
        environment.pop("CODEX_RELAY_TOKEN", None)
        environment.update(extra_environment)
        os.execvpe(command[0], list(command), environment)
    except BaseException as exc:
        print(f"detached launch failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        os._exit(127)


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: python -m localml_scheduler.deployments.aba_detached_token_launcher RUN_ID")
    project = Path.cwd().resolve(strict=True)
    run_id = sys.argv[1]
    spec = build_launch_for_run(project, run_id)
    verify_mlevolve_runtime(project, run_id)
    verify_mlmaster_runtime(project, run_id)
    log_path = project / ".cache" / "aba_runs" / "logs" / f"{run_id}.controller.log"
    events_path = project / ".cache" / "aba_runs" / "events" / f"{run_id}.jsonl"
    if log_path.exists() or events_path.exists():
        raise SystemExit("run ID already has controller or scheduler evidence")
    command = (
        sys.executable,
        "localml_scheduler/execution/aba_host_guard.py",
        str(project),
        "--",
        sys.executable,
        "-m",
        "localml_scheduler.execution.aba_scoped_relay_entry",
        agent_script_for_run(run_id),
        *spec.arguments,
    )
    token = sys.stdin.buffer.readline(66)
    pid = launch_detached(token, command, spec.environment, log_path)
    print(f"controller_pid={pid}")


if __name__ == "__main__":
    main()
