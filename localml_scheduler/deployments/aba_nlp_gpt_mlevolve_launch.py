"""Build guarded, plugin-free public NLP MLEvolve/GPT-6 ABA launches."""

from __future__ import annotations

from pathlib import Path
import re

from .aba_gpt_mlmaster_launch import LaunchSpec


_RUN_ID = re.compile(
    r"(?P<task>google_quest|jigsaw|chaii|insults)_a100_mlevolve_gpt6_baseline_[0-9]{8}_[0-9]{4,6}\Z"
)
_COMPETITIONS = {
    "google_quest": "google-quest-challenge",
    "jigsaw": "jigsaw-toxic-comment-classification-challenge",
    "chaii": "chaii-hindi-and-tamil-question-answering",
    "insults": "detecting-insults-in-social-commentary",
}


def build_launch(project: Path, run_id: str) -> LaunchSpec:
    """Describe a public-only run without mutating the supplied YAML."""
    if not project.is_absolute() or len(project.parts) < 4:
        raise ValueError("project must be a narrow absolute path")
    match = _RUN_ID.fullmatch(run_id)
    if match is None:
        raise ValueError("run ID must be a supported NLP MLEvolve GPT-6 baseline identifier")

    cache = project / ".cache"
    task_id = _COMPETITIONS[match.group("task")]
    if match.group("task") == "chaii":
        data = cache / "chaii_offline/prepared/public"
    elif match.group("task") == "insults":
        data = cache / task_id / "prepared/public"
    else:
        data = cache / task_id
    description = data / "description.md"
    run_root = cache / "aba_runs"
    relay = "http://127.0.0.1:18003"
    return LaunchSpec(
        environment={
            "MLEVOLVE_CONFIG_FILE": str(project / "Agent/MLEvolve/config/MLEvolve_config.yaml"),
            "MLEVOLVE_BASELINE_EVENTS_FILE": str(run_root / "events" / f"{run_id}.jsonl"),
            "LIGHTNING_PLUGINS": "",
            "CUDA_VISIBLE_DEVICES": "0",
            "GRADING_SERVER_PORT": "5001",
            "CODEX_RELAY_URL": relay,
            "PYTHONUNBUFFERED": "1",
        },
        arguments=(
            f"data_dir={data}",
            f"dataset_dir={cache}",
            f"desc_file={description}",
            f"log_dir={run_root / 'logs'}",
            "workspace_dir=/tmp/.cache/aba_runs/workspaces",
            f"exp_name={run_id}",
            f"exp_id={task_id}",
            f"torch_hub_dir={cache / 'aba_hf/torch'}",
            f"agent.memory_embedding_model_path={cache / 'models/bge-base-en-v1.5'}",
            "agent.code.model=gpt-6-luna",
            "agent.feedback.model=gpt-6-luna",
            f"agent.code.base_url={relay}/v1",
            f"agent.feedback.base_url={relay}/v1",
            "agent.code.api_key=relay-scoped",
            "agent.feedback.api_key=relay-scoped",
        ),
    )
