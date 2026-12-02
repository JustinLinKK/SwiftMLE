"""Observed phase timing must never become an unsupported forecast."""

from dataclasses import replace
from hashlib import sha256
import json

import pytest

from localml_scheduler.adapters.v511_completion_phases import (
    completion_phase_sample, read_completion_phase_sample,
)
from localml_scheduler.adapters.v511_feedback_receipt import SCHEMA as FEEDBACK_SCHEMA
from localml_scheduler.adapters.v511_training_receipts import TrainingReceiptState


def _sample():
    training = TrainingReceiptState(
        source_sha256="a" * 64, pid=123, epochs=1, steps_per_epoch=2,
        successful_updates=2, total_optimizer_updates=2,
        started_monotonic_ns=2_000_000_000,
        first_update_monotonic_ns=3_000_000_000,
        last_update_monotonic_ns=5_000_000_000,
        last_receipt_monotonic_ns=5_000_000_000,
    )
    result = {
        "v511_source_sha256": training.source_sha256,
        "v511_runner_started_monotonic_ns": 1_000_000_000,
        "v511_terminal_monotonic_ns": 7_000_000_000,
    }
    feedback = {
        "schema": FEEDBACK_SCHEMA, "job_id": "job-one",
        "source_sha256": training.source_sha256,
        "terminal_monotonic_ns": 7_000_000_000,
        "feedback_monotonic_ns": 8_000_000_000,
        "finished_at": "2026-11-21T00:00:00+00:00",
    }
    return training, result, feedback


def test_phase_sample_uses_only_same_source_ordered_clocks():
    training, result, feedback = _sample()
    observed = completion_phase_sample(
        job_id="job-one", hardware_key="a10g-uuid", training=training,
        worker_result=result, feedback=feedback,
    )
    assert (observed["startup_seconds"], observed["finish_seconds"],
            observed["delivery_seconds"]) == (2.0, 2.0, 1.0)
    assert observed["role"] == "completed_same_source_observation"
    assert observed["schema"] != "measured_phase_model_v1"


def test_phase_sample_abstains_on_incomplete_or_crossed_evidence():
    training, result, feedback = _sample()
    with pytest.raises(ValueError, match="incomplete"):
        completion_phase_sample(
            job_id="job-one", hardware_key="a10g-uuid",
            training=replace(training, successful_updates=1),
            worker_result=result, feedback=feedback,
        )
    with pytest.raises(ValueError, match="clocks"):
        completion_phase_sample(
            job_id="job-one", hardware_key="a10g-uuid", training=training,
            worker_result={**result, "v511_terminal_monotonic_ns": 4_000_000_000},
            feedback=feedback,
        )
    with pytest.raises(ValueError, match="mixed"):
        completion_phase_sample(
            job_id="job-one", hardware_key="a10g-uuid", training=training,
            worker_result=result, feedback={**feedback, "job_id": "other"},
        )


def test_phase_reader_requires_real_fixed_plan_and_matching_files(tmp_path):
    source_dir = tmp_path / "scheduler_sources" / "candidate_1"
    source_dir.mkdir(parents=True)
    result_dir = tmp_path / "scheduler_results"
    result_dir.mkdir()
    source = source_dir / "runfile.py"
    source.write_text(
        "import torch\n"
        "from torch.utils.data import DataLoader, TensorDataset\n"
        "TRAIN_EPOCHS = 1\n"
        "train_loader = DataLoader(TensorDataset(torch.ones(4, 2)), batch_size=2)\n"
        "STEPS_PER_EPOCH = len(train_loader)\n"
        "TOTAL_OPTIMIZER_UPDATES = TRAIN_EPOCHS * STEPS_PER_EPOCH\n"
        "model = torch.nn.Linear(2, 1)\n"
        "optimizer = torch.optim.AdamW(model.parameters())\n"
        "for epoch in range(TRAIN_EPOCHS):\n"
        "    for batch in train_loader:\n"
        "        optimizer.zero_grad()\n"
        "        model(batch[0]).sum().backward()\n"
        "        optimizer.step()\n"
    )
    digest = sha256(source.read_bytes()).hexdigest()
    rows = [
        {"kind": "start", "source_sha256": digest, "pid": 123,
         "monotonic_ns": 2_000_000_000,
         "plan": {"source_sha256": digest, "epochs": 1}},
        {"kind": "loader_length", "source_sha256": digest, "pid": 123,
         "monotonic_ns": 2_500_000_000, "steps_per_epoch": 2,
         "total_optimizer_updates": 2},
        {"kind": "successful_update", "source_sha256": digest, "pid": 123,
         "monotonic_ns": 3_000_000_000, "global_step": 1},
        {"kind": "successful_update", "source_sha256": digest, "pid": 123,
         "monotonic_ns": 5_000_000_000, "global_step": 2},
    ]
    (source_dir / "working").mkdir()
    training_path = source_dir / "working" / "v511_training_receipts.jsonl"
    training_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    result_path = result_dir / "result_candidate_1.json"
    result_path.write_text(json.dumps({
        "v511_source_sha256": digest,
        "v511_runner_started_monotonic_ns": 1_000_000_000,
        "v511_terminal_monotonic_ns": 7_000_000_000,
    }))
    feedback_path = result_dir / "v511_feedback_candidate_1.json"
    feedback_path.write_text(json.dumps({
        "schema": FEEDBACK_SCHEMA, "job_id": "job-one",
        "source_sha256": digest, "terminal_status": "COMPLETED",
        "terminal_monotonic_ns": 7_000_000_000,
        "feedback_monotonic_ns": 8_000_000_000,
        "finished_at": "2026-11-21T00:00:00+00:00",
    }))
    observed = read_completion_phase_sample(
        job_id="job-one", node_id="candidate_1", hardware_key="a10g-uuid", source_path=source,
        training_receipt_path=training_path, worker_result_path=result_path,
        feedback_receipt_path=feedback_path,
    )
    assert (observed["startup_seconds"], observed["finish_seconds"],
            observed["delivery_seconds"]) == (2.0, 2.0, 1.0)
    training_path.rename(training_path.with_suffix(".saved"))
    training_path.symlink_to(training_path.with_suffix(".saved"))
    with pytest.raises(ValueError, match="missing or linked"):
        read_completion_phase_sample(
            job_id="job-one", node_id="candidate_1", hardware_key="a10g-uuid", source_path=source,
            training_receipt_path=training_path, worker_result_path=result_path,
            feedback_receipt_path=feedback_path,
        )
    training_path.unlink()
    training_path.with_suffix(".saved").rename(training_path)
    source.write_text(source.read_text() + "# source changed\n")
    with pytest.raises(ValueError):
        read_completion_phase_sample(
            job_id="job-one", node_id="candidate_1", hardware_key="a10g-uuid", source_path=source,
            training_receipt_path=training_path, worker_result_path=result_path,
            feedback_receipt_path=feedback_path,
        )
