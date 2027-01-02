"""Optional bounded source preflight before ML-Master executes a candidate."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import re
from runpy import run_path
import sys
from typing import Any

from .paths import MLEVOLVE_ROOT, expose_components

_PREFLIGHT_V3_MODULE_NAME = "mlevolve_preflight_v3"


def load_preflight_v3_module() -> Any:
    """Load MLEvolve's preflight_v3 coordinator without altering sys.path priority."""
    cached = sys.modules.get(_PREFLIGHT_V3_MODULE_NAME)
    if cached is not None:
        return cached
    module_path = MLEVOLVE_ROOT / "engine" / "preflight_v3.py"
    if not module_path.is_file():
        raise FileNotFoundError(f"Missing preflight_v3 module: {module_path}")
    spec = importlib.util.spec_from_file_location(_PREFLIGHT_V3_MODULE_NAME, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load spec for {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[_PREFLIGHT_V3_MODULE_NAME] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(_PREFLIGHT_V3_MODULE_NAME, None)
        raise
    return module


def preflight_v3_guidance(task_key: str) -> list[str]:
    """Return the shared Staged Training Validation v0.4.x contract prompt lines."""
    lines = [
        "**Shared Execution Contract (Staged Training Validation v0.4.x):**",
        "• Keep module import free of file I/O, dataset downloads, training, and CUDA calls; run entry logic inside `train(state, context)` under `if __name__ == '__main__':`.",
        "• Define top-level pure-literal `PREFLIGHT_SUBMISSION = {'version': 1, 'kind': 'pytorch', 'entrypoint': 'candidate:train', 'dependencies': [], 'resources': [{'name': 'train', 'kind': 'dataset', 'path': './input/train.csv', 'required': True, 'startup_read': True}], 'inputs': {'source': 'files', 'features': {'x': {'shape': ['batch', 8], 'dtype': 'float32'}}, 'target': {'shape': ['batch', 1], 'dtype': 'float32', 'convention': 'regression'}}, 'settings': {'seed': 42, 'train_batch_size': 16, 'cpu_batch_size': 2, 'precision': 'fp32', 'device': 'cuda', 'parameters': {}}, 'pipeline': {'dataset': 'candidate:dataset', 'transform': 'candidate:transform', 'collate': 'candidate:collate', 'model': 'candidate:model', 'optimizer': 'candidate:optimizer', 'forward': 'candidate:forward', 'loss': 'candidate:loss'}}` (adapt `resources`, `inputs.features`, and `inputs.target` to the active task; never invent synthetic proxies).",
        "• For `kind: 'pytorch'`, implement shared `dataset(context)`, `transform(sample, context)`, `collate(samples, context)` (returning `{'features': ..., 'target': ...}`), `model(context)`, `optimizer(model, context)`, `forward(model, batch, context)`, `loss(outputs, batch, context)`. If declaring held-out validation, include all three with exact signatures: `validation_dataset(context)`, `validation_predict(model, batch, context)`, and `validation_metric(predictions, batch, context)` (`batch` is the collated dict — read `batch['target']`, NOT a raw tensor). Do NOT decorate pipeline hooks with `@torch.no_grad()` or `@torch.inference_mode()` (causes `SUB004`); use `with torch.no_grad():` inside the function body. Preflight runs with `cpu_batch_size=2` by default; standard pretrained `timm`/`segmentation_models_pytorch` backbones with `BatchNorm` work normally (use `drop_last=True` on train `DataLoader` when needed).",
        "• For non-neural `kind: 'cpu'` models (e.g., LightGBM/XGBoost/Ridge), set `kind: 'cpu'`, `settings.device = 'cpu'`, and expose `dataset`, `transform`, `collate`, `model`, `fit(model, batch, context)`, `predict(model, batch, context)` instead of optimizer/forward/loss. Return 1D numpy arrays (e.g., np.array(texts, dtype=object) of shape (batch,), never a scalar string or raw Python list) for features/targets so batch_size=1 preserves rank 1, and guard fit() for small batches (e.g., min_df=1 when len(X) < 5; skip/fallback tree fit if len(X) < 2).",
        "• For standalone Triton use `kind: 'triton'`, `settings.device: 'cuda'`, `inputs.target: None`, and `pipeline: {'inputs': 'candidate:inputs'}`. The inputs(context) hook returns `{operator_name: (tensor, ...)}`; the entrypoint(state, context) calls each `context['operators'][name](*state.batch[name])` and returns `{name: checked_output}`. For mixed PyTorch/Triton retain `kind: 'pytorch'` and its shared hooks, invoking the bound operators from the real forward/loss path.",
        "• Declare every Triton operator with `backend: 'triton'`, `implementation`, `cpu_reference`, representative `inputs`, `gradient_inputs`, and `triton.kernels` references. List only kernels and candidate JIT helpers used by the submitted path; retain every required forward/backward helper and provide a complete executable fixture reaching each required path. A reference alone is not a fixture. Obtain exact shapes, dtypes, strides, storage sizes and aliases from the actual bounded CPU inputs; do not invent layouts.",
        "• For autotuned kernels, supply one selected real configuration under `triton.configurations` keyed by its kernel reference, including its actual launch parameters; do not run autotuning or invent a configuration. Declare intended GPU/toolchain metadata and actual resource paths. The checking worker resolves omitted or 'auto' required torch/triton/numpy dependency pins from observed package metadata; explicit mismatches, missing packages and optional declarations remain blocked. Missing target, configuration or fixture evidence must remain incomplete.",
        "• Ensure `PREFLIGHT_SUBMISSION['inputs']['features']` keys exactly match the dict keys returned by `collate(samples, context)['features']` (declare `token_type_ids` or extra numeric features if collated), and use `['batch', None]` for dynamically padded sequence tensors (if declaring validation_dataset, pad train and validation batches to the same fixed length in collate(), or omit optional validation_* hooks when using dynamic padding, so DAT001 feature dims match).",
        "• Use schema-valid `dtype` strings only: `bool`, `uint8`, `int8`, `int16`, `int32`, `int64`, `float16`, `float32`, `float64`, `bfloat16`, `string` (never `'str'`), or `dataframe`; for `target.convention` use one of `regression`, `class_index`, `binary`, `multilabel`, `one_hot`. When `convention` is `'class_index'` or `'one_hot'`, you MUST include `'num_classes': <int>` in `inputs.target` (or `SUB001` will reject it).",
    ]
    task_notes = {
        "petfinder-pawpularity-score": (
            "• For petfinder-pawpularity-score, declare `./input/train.csv` (`startup_read: True`), `./input/train` (`startup_read: True`), `./input/test.csv` (`startup_read: False`), and `./input/sample_submission.csv` (`startup_read: False`); target `Pawpularity` (`shape: ['batch']`, `dtype: 'float32'`, `convention: 'regression'`)."
        ),
        "cassava-leaf-disease-classification": (
            "• For cassava-leaf-disease-classification, declare `./input/train.csv` (`startup_read: True`), `./input/train_images` (`startup_read: True`), `./input/test_images` (`startup_read: False`), and `./input/sample_submission.csv` (`startup_read: False`); target 5 classes (`shape: ['batch']`, `dtype: 'int64'`, `convention: 'class_index'`, `num_classes: 5`)."
        ),
        "uw-madison-gi-tract-image-segmentation": (
            "• For uw-madison-gi-tract-image-segmentation, declare `./input/train.csv` (`startup_read: True`), `./input/train` (`startup_read: True`), `./input/test.csv` (`startup_read: False`), `./input/test` (`startup_read: False`), and `./input/sample_submission.csv` (`startup_read: False`); 3-class segmentation mask (`dtype: 'float32'`, `convention: 'multilabel'`)."
        ),
        "seti-breakthrough-listen": (
            "• For seti-breakthrough-listen, declare `./input/train_labels.csv` (`startup_read: True`), `./input/train` (`startup_read: True`), `./input/test` (`startup_read: False`), and `./input/sample_submission.csv` (`startup_read: False`); binary target (`shape: ['batch']` or `['batch', 1]`, `dtype: 'float32'`, `convention: 'binary'`)."
        ),
        "freesound-audio-tagging-2019": (
            "• For freesound-audio-tagging-2019, declare `./input/train_curated.csv` (`startup_read: True`), `./input/FSDKaggle2019.audio_train_curated` (`startup_read: True`), `./input/FSDKaggle2019.audio_test` (`startup_read: False`), and `./input/sample_submission.csv` (`startup_read: False`); 80-class multilabel target (`shape: ['batch', 80]`, `dtype: 'float32'`, `convention: 'multilabel'`)."
        ),
        "google-quest-challenge": (
            "• For google-quest-challenge, declare `./input/train.csv` (`startup_read: True`), `./input/test.csv` (`startup_read: False`), and `./input/sample_submission.csv` (`startup_read: False`), and keep all 30 target columns (`shape: ['batch', 30]`, `dtype: 'float32'`, `convention: 'regression'`)."
        ),
        "chaii-hindi-and-tamil-question-answering": (
            "• For chaii-hindi-and-tamil-question-answering, declare `./input/train.csv` (`startup_read: True`), `./input/test.csv` (`startup_read: False`), and `./input/sample_submission.csv` (`startup_read: False`); QA start/end span target (`shape: ['batch', 2]`, `dtype: 'int64'`, `convention: 'class_index'`, `num_classes: <max_seq_len>` — `num_classes` is required!)."
        ),
        "detecting-insults-in-social-commentary": (
            "• For detecting-insults-in-social-commentary, declare `./input/train.csv` (`startup_read: True`), `./input/test.csv` (`startup_read: False`), and `./input/sample_submission_null.csv` (`startup_read: False`), with `convention: 'binary'` target for AUC evaluation (e.g., `shape: ['batch']` or `['batch', 1]`, `dtype: 'float32'`, matching `collate()['target']`)."
        ),
    }
    if task_key in task_notes:
        lines.append(task_notes[task_key])
    return lines


def write_v3_decision(
    *,
    run_wd: Path,
    node_id: Any,
    decision: dict[str, Any],
    execution_status: str,
    scheduler_job_id: str | None = None,
    cancel_requested: bool = False,
    late_rejection_raced_with_gpu: bool = False,
) -> Path:
    """Persist a v0.4.x preflight decision matching MLEvolve's decision_v3.json schema."""
    safe_id = re.sub(r"[^A-Za-z0-9_-]", "_", str(node_id))
    decision_path = Path(run_wd) / "preflight" / safe_id / "decision_v3.json"
    decision_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "checker_status": decision.get("checker_status"),
        "admission_allowed": bool(decision.get("admission_allowed")),
        "provisional": bool(decision.get("provisional")),
        "validated": bool(decision.get("validated")),
        "execution_status": execution_status,
        "request_id": decision.get("request_id"),
        "candidate_hash": decision.get("candidate_hash"),
        "manifest_hash": decision.get("manifest_hash"),
        "scheduler_job_id": scheduler_job_id,
        "cancel_requested": cancel_requested,
        "late_rejection_raced_with_gpu": late_rejection_raced_with_gpu,
        "diagnostics": decision.get("diagnostics") or [],
        "report": decision.get("report"),
    }
    decision_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return decision_path


def prepare_petfinder_staged_manifest(
    source: Path, node_id: str, data_dir: Path, workspace: Path,
) -> Path | None:
    """Reuse the bounded Petfinder adapter contract without importing agent packages."""
    builder = MLEVOLVE_ROOT / "engine" / "staged_petfinder.py"
    prepare = run_path(str(builder))["prepare_petfinder_manifest"]
    return prepare(source, node_id, data_dir, workspace)


def prepare_seti_staged_manifest(
    source: Path, node_id: str, data_dir: Path, workspace: Path,
) -> Path | None:
    """Build a real SETI fixture only when the candidate exposes a safe adapter."""
    builder = MLEVOLVE_ROOT / "engine" / "staged_seti.py"
    prepare = run_path(str(builder))["prepare_seti_manifest"]
    return prepare(source, node_id, data_dir, workspace)


def prepare_cassava_staged_manifest(
    source: Path, node_id: str, data_dir: Path, workspace: Path,
) -> Path | None:
    """Build a bounded labeled Cassava fixture for an honest candidate adapter."""
    builder = MLEVOLVE_ROOT / "engine" / "staged_cassava.py"
    return run_path(str(builder))["prepare_cassava_manifest"](source, node_id, data_dir, workspace)


def prepare_uw_madison_staged_manifest(
    source: Path, node_id: str, data_dir: Path, workspace: Path,
) -> Path | None:
    """Build the public-only segmentation fixture for a faithful adapter."""
    builder = MLEVOLVE_ROOT / "engine" / "staged_uw_madison.py"
    return run_path(str(builder))["prepare_uw_madison_manifest"](
        source, node_id, data_dir, workspace)


class PreflightPlugin:
    def __init__(self, workspace: Path, execution_timeout_seconds: int | None = 3600) -> None:
        self.workspace = Path(workspace).resolve()
        self.execution_timeout_seconds = execution_timeout_seconds

    def check(self, code: str, node_id: str) -> dict[str, Any]:
        """Persist a checker report; return its admission decision and path."""
        expose_components()
        from Preflight_checker.preflight import check_source
        from Preflight_checker.plugin import DockerStaticChecker

        node_dir = self.workspace / "working" / "preflight" / str(node_id)
        node_dir.mkdir(parents=True, exist_ok=True)
        checker = (
            DockerStaticChecker(os.environ["LIGHTNING_PREFLIGHT_DOCKER_IMAGE"])
            if os.environ.get("LIGHTNING_PREFLIGHT_DOCKER_IMAGE") else check_source
        )
        memory_gib = os.environ.get("LIGHTNING_CANDIDATE_MEMORY_LIMIT_GIB", "").strip()
        candidate_memory_limit_bytes = None
        if memory_gib:
            candidate_memory_limit_bytes = int(memory_gib) * 1024**3
            if candidate_memory_limit_bytes <= 0:
                raise ValueError("LIGHTNING_CANDIDATE_MEMORY_LIMIT_GIB must be positive")
        report = checker(
            code,
            filename=f"ml-master-node-{node_id}.py",
            execution_timeout_seconds=self.execution_timeout_seconds,
            working_directory=self.workspace,
            candidate_memory_limit_bytes=candidate_memory_limit_bytes,
        )
        report_path = node_dir / "report.json"
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return {**report, "report_path": str(report_path)}
