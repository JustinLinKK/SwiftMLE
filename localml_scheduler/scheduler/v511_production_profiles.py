"""Asynchronously prepare source-bound A10G profiles outside scheduler ticks."""

from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import re
import subprocess

from ..benchmarks.a10_feedback_latency.async_preparation import PreparedPredictor
from ..adapters.v511_fixed_training_plan import extract_fixed_training_plan
from ..domain import BatchResolution, TrainingJob
from ..prediction.fingerprint_preparation import FingerprintPredictor


def _gpu_uuid() -> str:
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"],
        text=True, capture_output=True, check=False, timeout=5,
    )
    values = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if result.returncode or len(values) != 1 or not values[0].startswith("GPU-"):
        raise ValueError("paired v5.1.1 requires exactly one identified GPU")
    return values[0]


def _source_closure(project_root: Path) -> dict[str, str]:
    root = Path(project_root).resolve(strict=True)
    sources: dict[str, str] = {}
    for relative in ("localml_scheduler", "Agent/MLEvolve"):
        tree = root / relative
        if not tree.is_dir():
            raise ValueError("paired source closure is incomplete")
        for source in sorted(tree.rglob("*.py")):
            relative_source = source.relative_to(root)
            if (source.is_symlink() or not source.is_file()
                    or ".cache" in relative_source.parts):
                continue
            sources[relative_source.as_posix()] = sha256(source.read_bytes()).hexdigest()
    if not sources:
        raise ValueError("paired source closure is empty")
    return sources


class V511ProductionProfiles:
    """Only published, source-matched CPU preparations can enter the controller."""

    def __init__(self, predictor, hardware, *, project_root: Path, backend: str,
                 gpu_uuid: str | None = None, prepared=None):
        if not getattr(predictor, "available", False) or getattr(predictor, "_released", None) is None:
            raise ValueError("paired v5.1.1 requires the released separate predictor")
        if hardware.gpu_name.upper().find("A10G") < 0:
            raise ValueError("paired v5.1.1 requires the verified A10G")
        if backend not in {"cuda_process", "mps_process"}:
            raise ValueError("unsupported paired execution backend")
        self._gpu_uuid = gpu_uuid or _gpu_uuid()
        self._fingerprint = FingerprintPredictor(
            predictor, predictor._released, gpu_uuid=self._gpu_uuid,
            runtime_identity=asdict(hardware), backend=backend,
            profile_source="ml_predictor", source_closure=_source_closure(project_root),
            optional_async=False,
        )
        self._prepared = prepared or PreparedPredictor(
            self._fingerprint, asynchronous=True, prepare_on_read=False,
            hardware="A10G", hardware_key=hardware.hardware_key,
            profile_source="ml_predictor",
        )
        self._excluded: set[str] = set()

    @staticmethod
    def _eligible(job: TrainingJob) -> bool:
        digest = job.metadata.get("v511_declared_source_sha256")
        receipt = job.metadata.get("v511_cpu_loader_receipt")
        if (not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None
                or not isinstance(receipt, dict)
                or receipt.get("schema") != "v511_cpu_loader_length_v1"
                or receipt.get("source_sha256") != digest
                or receipt.get("steps_per_epoch") != job.metadata.get("runtime_steps_per_epoch")):
            return False
        source = Path(job.baseline_model_path)
        if not source.is_file() or source.is_symlink() or source.stat().st_size > 1024 * 1024:
            return False
        content = source.read_bytes()
        if sha256(content).hexdigest() != digest:
            return False
        plan = extract_fixed_training_plan(content.decode("utf-8"))
        return bool(plan is not None and plan.source_sha256 == digest
                    and job.metadata.get("runtime_planned_epochs") == plan.epochs
                    and job.metadata.get("runtime_total_optimizer_updates")
                    == plan.epochs * receipt["steps_per_epoch"])

    def observe(self, jobs: list[TrainingJob]) -> dict[str, dict]:
        """Queue missing profiles; return only fully ready, current-source profiles."""
        profiles: dict[str, dict] = {}
        for job in jobs:
            if job.job_id in self._excluded:
                continue
            try:
                if not self._eligible(job):
                    self._excluded.add(job.job_id)
                    continue
                batch = BatchResolution.resolved_batch_size(job)
                self._prepared.enqueue(job, batch)
                if self._prepared.ready(job, batch):
                    profile = self._prepared.predict_profile_options(job, [batch])[batch]
                    if (self._eligible(job)
                            and profile.get("v511_fingerprint", {}).get("schema")
                            == "fifo_training_fingerprint_v1"):
                        profile["v511_source_sha256"] = job.metadata["v511_declared_source_sha256"]
                        profiles[job.job_id] = profile
            except (OSError, ValueError, TypeError, KeyError, RuntimeError):
                self._excluded.add(job.job_id)
        return profiles

    @property
    def failures(self) -> dict:
        return self._prepared.failures

    def stop(self) -> bool:
        self._prepared.stop(timeout=3)
        fingerprint_stopped = self._fingerprint.stop(timeout=3)
        return bool(self._prepared.stop(timeout=3) and fingerprint_stopped)
