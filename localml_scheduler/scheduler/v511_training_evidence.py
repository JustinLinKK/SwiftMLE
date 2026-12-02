"""Attach source-bound live optimizer receipts to an active scheduler job."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import stat

from ..adapters.v511_fixed_training_plan import extract_fixed_training_plan
from ..adapters.v511_training_receipts import read_training_receipts
from ..domain import TrainingJob


class TrainingEvidenceMismatch(ValueError):
    """A queued source-bound loader claim disagrees with live execution."""


def source_bound_training_snapshot(job: TrainingJob) -> TrainingJob | None:
    """Return a copied job with observed updates, or abstain if not started.

    The receipt is generated inside the candidate interpreter. It is useful
    operational evidence, but does not alone certify a predictor graph or a
    scheduler-owned memory bound.
    """
    source = Path(job.baseline_model_path)
    if not source.is_file() or source.is_symlink():
        return None
    plan = extract_fixed_training_plan(source.read_text(encoding="utf-8"))
    if (plan is None or job.max_epochs != plan.epochs
            or job.metadata.get("v511_declared_source_sha256") != plan.source_sha256):
        return None
    working = source.parent / "working"
    receipt = working / "v511_training_receipts.jsonl"
    if (not working.is_dir() or working.is_symlink()
            or not receipt.is_file() or receipt.is_symlink()
            or not stat.S_ISREG(receipt.stat().st_mode)):
        return None
    state = read_training_receipts(receipt, source_sha256=plan.source_sha256,
                                   source_path=source)
    if state.epochs != plan.epochs or state.steps_per_epoch is None:
        return None
    cpu_receipt = job.metadata.get("v511_cpu_loader_receipt")
    if cpu_receipt is not None:
        if (not isinstance(cpu_receipt, dict)
                or cpu_receipt.get("schema") != "v511_cpu_loader_length_v1"
                or cpu_receipt.get("source_sha256") != plan.source_sha256
                or cpu_receipt.get("steps_per_epoch") != state.steps_per_epoch
                or job.metadata.get("runtime_steps_per_epoch") != state.steps_per_epoch):
            raise TrainingEvidenceMismatch("CPU loader probe disagrees with live update plan")
    if job.metadata.get("resolved_batch_size") is None:
        return None
    total = state.total_optimizer_updates
    assert total is not None
    phase = ("starting" if state.successful_updates == 0 else
             "finishing" if state.successful_updates == total else "training")
    identity = sha256(
        f"{job.job_id}:{plan.source_sha256}:{state.pid}".encode("utf-8")
    ).hexdigest()
    return job.copy(metadata={
        **job.metadata,
        "runtime_global_step": state.successful_updates,
        "runtime_steps_per_epoch": state.steps_per_epoch,
        "runtime_planned_epochs": state.epochs,
        "runtime_total_optimizer_updates": total,
        "runtime_completion_identity": identity,
        "runtime_nonupdate_phase_counter": 0,
        "v51_phase": phase,
        "trial_runner_ready": True,
    })
