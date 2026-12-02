"""Build plugin-free public SETI/Freesound ML-Master GPT-6 A100 launches."""

from __future__ import annotations

from pathlib import Path
import re

from .aba_gpt_mlmaster_launch import LaunchSpec


_RUN_ID = re.compile(
    r"(?P<task>seti|freesound)_a100_mlmaster_gpt6_baseline_[0-9]{8}_[0-9]{4,6}\Z"
)
_COMPETITIONS = {
    "seti": "seti-breakthrough-listen",
    "freesound": "freesound-audio-tagging-2019",
}


def build_launch(project: Path, run_id: str) -> LaunchSpec:
    if not project.is_absolute() or len(project.parts) < 4:
        raise ValueError("project must be a narrow absolute path")
    match = _RUN_ID.fullmatch(run_id)
    if match is None:
        raise ValueError("run ID must be a SETI or Freesound ML-Master GPT-6 baseline identifier")

    cache = project / ".cache"
    data = cache / _COMPETITIONS[match.group("task")]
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
