"""Build guarded, plugin-free ML-Master/DeepSeek ABA launches."""

from __future__ import annotations

from pathlib import Path
import re

from .aba_gpt_mlmaster_launch import LaunchSpec


_RUN_ID = re.compile(
    r"(?P<task>petfinder|cassava|uw_madison|google_quest|jigsaw|chaii|insults|seti|freesound)_a100_mlmaster_deepseek_baseline_[0-9]{8}_[0-9]{4,6}\Z"
)


def build_launch(project: Path, run_id: str) -> LaunchSpec:
    """Describe a fresh run; the relay token arrives later on standard input."""
    if not project.is_absolute() or len(project.parts) < 4:
        raise ValueError("project must be a narrow absolute path")
    match = _RUN_ID.fullmatch(run_id)
    if match is None:
        raise ValueError("run ID must be a supported ML-Master DeepSeek baseline identifier")

    cache = project / ".cache"
    if match.group("task") == "petfinder":
        data = cache / "petfinder-pawpularity-score"
        description = data / "description.md"
    elif match.group("task") == "uw_madison":
        data = cache / "uw-madison-gi-tract-image-segmentation/prepared/public"
        description = data / "description_A100.md"
    elif match.group("task") == "google_quest":
        data = cache / "google-quest-challenge"
        description = data / "description.md"
    elif match.group("task") == "jigsaw":
        data = cache / "jigsaw-toxic-comment-classification-challenge"
        description = data / "description.md"
    elif match.group("task") == "chaii":
        data = cache / "chaii_offline/prepared/public"
        description = data / "description.md"
    elif match.group("task") == "insults":
        data = cache / "detecting-insults-in-social-commentary/prepared/public"
        description = data / "description.md"
    elif match.group("task") == "seti":
        data = cache / "seti-breakthrough-listen"
        description = data / "description.md"
    elif match.group("task") == "freesound":
        data = cache / "freesound-audio-tagging-2019"
        description = data / "description.md"
    else:
        data = cache / "cassava-leaf-disease-classification"
        description = data / "description.md"
    run_root = cache / "aba_runs"
    relay = "http://127.0.0.1:18002/v1"
    token_ref = "${oc.env:CODEX_RELAY_TOKEN}"
    return LaunchSpec(
        environment={
            "MLMASTER_CONFIG_FILE": str(project / "Agent/ML-Master/utils/ML-Master_config.yaml"),
            "MLMASTER_BASELINE_EVENTS_FILE": str(run_root / "events" / f"{run_id}.jsonl"),
            "LIGHTNING_PLUGINS": "",
            "CUDA_VISIBLE_DEVICES": "0",
            "PYTHONUNBUFFERED": "1",
        },
        arguments=(
            f"data_dir={data}",
            f"dataset_dir={cache}",
            f"desc_file={description}",
            f"log_dir={run_root / 'logs'}",
            f"workspace_dir={run_root / 'workspaces'}",
            f"exp_name={run_id}",
            "agent.code.model=deepseek-flash",
            "agent.feedback.model=deepseek-flash",
            f"agent.code.base_url={relay}",
            f"agent.feedback.base_url={relay}",
            f"agent.code.api_key={token_ref}",
            f"agent.feedback.api_key={token_ref}",
        ),
    )
