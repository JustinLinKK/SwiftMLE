"""Build guarded, plugin-free MLEvolve/DeepSeek ABA launches."""

from __future__ import annotations

from pathlib import Path
import re

from .aba_gpt_mlmaster_launch import LaunchSpec


_RUN_ID = re.compile(
    r"(?P<task>cassava|uw_madison|google_quest|jigsaw|chaii|insults|seti|freesound)_a100_mlevolve_deepseek_baseline_[0-9]{8}_[0-9]{4,6}\Z"
)


def build_launch(project: Path, run_id: str) -> LaunchSpec:
    """Describe a fresh run; the relay token arrives later on standard input."""
    if not project.is_absolute() or len(project.parts) < 4:
        raise ValueError("project must be a narrow absolute path")
    match = _RUN_ID.fullmatch(run_id)
    if match is None:
        raise ValueError("run ID must be a supported MLEvolve DeepSeek baseline identifier")

    cache = project / ".cache"
    if match.group("task") == "uw_madison":
        task_id = "uw-madison-gi-tract-image-segmentation"
        data = cache / task_id / "prepared/public"
        description = data / "description_A100.md"
    elif match.group("task") == "google_quest":
        task_id = "google-quest-challenge"
        data = cache / task_id
        description = data / "description.md"
    elif match.group("task") == "jigsaw":
        task_id = "jigsaw-toxic-comment-classification-challenge"
        data = cache / task_id
        description = data / "description.md"
    elif match.group("task") == "chaii":
        task_id = "chaii-hindi-and-tamil-question-answering"
        data = cache / "chaii_offline/prepared/public"
        description = data / "description.md"
    elif match.group("task") == "insults":
        task_id = "detecting-insults-in-social-commentary"
        data = cache / task_id / "prepared/public"
        description = data / "description.md"
    elif match.group("task") == "seti":
        task_id = "seti-breakthrough-listen"
        data = cache / task_id
        description = data / "description.md"
    elif match.group("task") == "freesound":
        task_id = "freesound-audio-tagging-2019"
        data = cache / task_id
        description = data / "description.md"
    else:
        task_id = "cassava-leaf-disease-classification"
        data = cache / task_id
        description = data / "description.md"
    run_root = cache / "aba_runs"
    relay = "http://127.0.0.1:18002/v1"
    token_ref = "${oc.env:CODEX_RELAY_TOKEN}"
    return LaunchSpec(
        environment={
            "MLEVOLVE_CONFIG_FILE": str(project / "Agent/MLEvolve/config/MLEvolve_config.yaml"),
            "MLEVOLVE_BASELINE_EVENTS_FILE": str(run_root / "events" / f"{run_id}.jsonl"),
            "LIGHTNING_PLUGINS": "",
            "CUDA_VISIBLE_DEVICES": "0",
            "GRADING_SERVER_PORT": "5001",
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
            "agent.code.model=deepseek-flash",
            "agent.feedback.model=deepseek-flash",
            f"agent.code.base_url={relay}",
            f"agent.feedback.base_url={relay}",
            f"agent.code.api_key={token_ref}",
            f"agent.feedback.api_key={token_ref}",
        ),
    )
