"""Extract observed, same-host candidate phases without inferring a forecast."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

from .v511_feedback_receipt import (
    SCHEMA as FEEDBACK_SCHEMA,
    feedback_receipt_path as expected_feedback_receipt_path,
    read_feedback_receipt,
)
from .v511_fixed_training_plan import extract_fixed_training_plan
from .v511_training_receipts import TrainingReceiptState, read_training_receipts


def completion_phase_sample(
    *, job_id: str, hardware_key: str, training: TrainingReceiptState,
    worker_result: dict, feedback: dict,
) -> dict:
    """Measure one completed fixed-update candidate on a shared monotonic clock.

    The output is an observation, not a transferable phase model for another
    generated source. Unsupported, partial, or reordered evidence abstains.
    """
    source_digest = training.source_sha256
    if (not job_id or not hardware_key
            or training.total_optimizer_updates is None
            or training.successful_updates != training.total_optimizer_updates
            or training.successful_updates <= 0
            or training.first_update_monotonic_ns is None
            or training.last_update_monotonic_ns is None
            or not isinstance(worker_result, dict)
            or worker_result.get("v511_source_sha256") != source_digest
            or not isinstance(feedback, dict)
            or feedback.get("schema") != FEEDBACK_SCHEMA
            or feedback.get("job_id") != job_id
            or feedback.get("source_sha256") != source_digest):
        raise ValueError("incomplete or mixed candidate phase evidence")
    started = worker_result.get("v511_runner_started_monotonic_ns")
    terminal = worker_result.get("v511_terminal_monotonic_ns")
    delivered = feedback.get("feedback_monotonic_ns")
    if (any(type(value) is not int for value in (started, terminal, delivered))
            or not 0 < started <= training.started_monotonic_ns
            <= training.first_update_monotonic_ns
            <= training.last_update_monotonic_ns
            <= training.last_receipt_monotonic_ns <= terminal <= delivered
            or feedback.get("terminal_monotonic_ns") != terminal):
        raise ValueError("candidate phase clocks are incomplete or out of order")
    return {
        "schema": "v511_completion_phase_observation_v1",
        "role": "completed_same_source_observation",
        "job_id": job_id,
        "source_sha256": source_digest,
        "hardware_key": hardware_key,
        "successful_updates": training.successful_updates,
        "startup_seconds": (training.first_update_monotonic_ns - started) / 1e9,
        "finish_seconds": (terminal - training.last_update_monotonic_ns) / 1e9,
        "delivery_seconds": (delivered - terminal) / 1e9,
        "observed_at": feedback.get("finished_at"),
        "scope": "one completed generated source; not a phase forecast for queued sources",
    }


def read_completion_phase_sample(
    *, job_id: str, node_id: str, hardware_key: str, source_path: Path,
    training_receipt_path: Path, worker_result_path: Path,
    feedback_receipt_path: Path,
) -> dict:
    """Read a complete source-bound observation from one candidate directory."""
    source_path = Path(source_path)
    training_receipt_path = Path(training_receipt_path)
    worker_result_path = Path(worker_result_path)
    feedback_receipt_path = Path(feedback_receipt_path)
    node_directory = (source_path.parent.parent
                      if source_path.parent.name == "pre_review" else source_path.parent)
    if (not source_path.is_file() or source_path.is_symlink()
            or not training_receipt_path.is_file() or training_receipt_path.is_symlink()
            or not worker_result_path.is_file() or worker_result_path.is_symlink()
            or source_path.name != "runfile.py" or node_directory.name != node_id
            or node_directory.parent.name != "scheduler_sources"
            or node_directory.parent.parent != worker_result_path.parent.parent
            or worker_result_path.parent.name != "scheduler_results"
            or worker_result_path.name != f"result_{node_id}.json"
            or training_receipt_path != source_path.parent / "working" / "v511_training_receipts.jsonl"
            or feedback_receipt_path != expected_feedback_receipt_path(worker_result_path, node_id)):
        raise ValueError("candidate source or worker result is missing or linked")
    source = source_path.read_bytes()
    digest = sha256(source).hexdigest()
    plan = extract_fixed_training_plan(source.decode("utf-8"))
    if plan is None or plan.source_sha256 != digest:
        raise ValueError("candidate has no strict source-bound training plan")
    training = read_training_receipts(
        training_receipt_path, source_sha256=digest,
        source_path=source_path, require_complete=True,
    )
    if training.epochs != plan.epochs:
        raise ValueError("runtime epochs differ from source training plan")
    worker_result = json.loads(worker_result_path.read_text(encoding="utf-8"))
    feedback = read_feedback_receipt(
        feedback_receipt_path, job_id=job_id, source_sha256=digest,
    )
    return completion_phase_sample(
        job_id=job_id, hardware_key=hardware_key,
        training=training, worker_result=worker_result, feedback=feedback,
    )
