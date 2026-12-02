"""Build the guarded, plugin-free Petfinder GPT baseline launch on ABA.

The caller transports the short-lived relay token on standard input. This
module deliberately never places it in environment overrides or arguments.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import shlex
from collections.abc import Mapping


_RUN_ID = re.compile(r"petfinder_a100_mlmaster_gpt6_baseline_[0-9]{8}_[0-9]{4,6}\Z")


@dataclass(frozen=True)
class LaunchSpec:
    environment: dict[str, str]
    arguments: tuple[str, ...]


def build_launch(project: Path, run_id: str) -> LaunchSpec:
    """Describe one fresh run without mutating the supplied YAML or data."""
    if not project.is_absolute() or len(project.parts) < 4:
        raise ValueError("project must be a narrow absolute path")
    if not _RUN_ID.fullmatch(run_id):
        raise ValueError("run ID must be a Petfinder GPT baseline identifier")

    cache = project / ".cache"
    data = cache / "petfinder-pawpularity-score"
    run_root = cache / "aba_runs"
    relay = "http://127.0.0.1:18003"
    return LaunchSpec(
        environment={
            "MLMASTER_CONFIG_FILE": str(project / "Agent/ML-Master/utils/ML-Master_config.yaml"),
            "MLMASTER_BASELINE_EVENTS_FILE": str(run_root / "events" / f"{run_id}.jsonl"),
            "LIGHTNING_PLUGINS": "",
            "CUDA_VISIBLE_DEVICES": "0",
            "CODEX_RELAY_URL": relay,
            "PYTHONUNBUFFERED": "1",
        },
        arguments=(
            f"data_dir={data}",
            f"dataset_dir={cache}",
            f"desc_file={data / 'description.md'}",
            f"log_dir={run_root / 'logs'}",
            f"workspace_dir={run_root / 'workspaces'}",
            f"exp_name={run_id}",
            "agent.code.model=gpt-6-luna",
            "agent.feedback.model=gpt-6-luna",
            f"agent.code.base_url={relay}/v1",
            f"agent.feedback.base_url={relay}/v1",
            "agent.code.api_key=relay-scoped",
            "agent.feedback.api_key=relay-scoped",
        ),
    )


def build_detached_token_launch(
    command: tuple[str, ...], environment: Mapping[str, str], log_path: Path
) -> str:
    """Read a token before SSH detaches, then pipe it into a nohup child."""
    if not command or not log_path.is_absolute():
        raise ValueError("command and absolute log path are required")
    if any(not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", key) for key in environment):
        raise ValueError("invalid environment name")
    assignments = " ".join(
        f"{key}={shlex.quote(value)}" for key, value in environment.items()
    )
    program = " ".join(shlex.quote(argument) for argument in command)
    if assignments:
        program = f"env {assignments} {program}"
    return (
        "IFS= read -r relay_token || exit 30\n"
        f"printf '%s\\n' \"$relay_token\" | nohup {program} > {shlex.quote(str(log_path))} 2>&1 &\n"
        "launched_pid=$!\n"
        "unset relay_token\n"
        "printf 'controller_pid=%s\\n' \"$launched_pid\"\n"
    )
