"""A new generated source receives only a validated same-graph phase proxy."""

from datetime import datetime, timezone
from hashlib import sha256

import pytest

from localml_scheduler.scheduler.v511_phase_envelope import (
    bind_phase_observation, phase_model_from_completed,
)


NOW = datetime(2026, 11, 21, 22, 0, tzinfo=timezone.utc)


def _digest(index):
    return sha256(str(index).encode()).hexdigest()


def _profile(source):
    return {"batch_size": 32, "v511_fingerprint": {
        "schema": "fifo_training_fingerprint_v1", "exact": "graph-and-recipe-one",
        "source_provenance": {"files": [{"path": "/candidate/runfile.py", "sha256": source}]},
    }}


def _sample(index, *, finish=2.0):
    return {
        "schema": "v511_completion_phase_observation_v1",
        "role": "completed_same_source_observation",
        "job_id": f"job-{index}", "source_sha256": _digest(index),
        "hardware_key": "a10g-host", "successful_updates": 100,
        "startup_seconds": 4.0, "finish_seconds": finish,
        "delivery_seconds": 0.5,
        "observed_at": "2026-11-21T21:59:00+00:00",
    }


def test_three_independent_same_graph_samples_form_labeled_envelope():
    completed = [bind_phase_observation(_sample(i), _profile(_digest(i)), backend="cuda_process")
                 for i in range(3)]
    model = phase_model_from_completed(
        target_job_signature="target-job", target_source_sha256=_digest(99),
        target_profile=_profile(_digest(99)), hardware_key="a10g-host",
        backend="cuda_process", completed=completed, now=NOW,
    )
    assert model is not None
    assert model["model_role"] == "three_source_same_graph_empirical_envelope_proxy"
    assert model["job_signature"] == "target-job"
    assert (model["startup_seconds"], model["finish_seconds"],
            model["delivery_seconds"]) == (6.25, 3.25, 1.0)
    assert model["pause_seconds"] == model["resume_seconds"] == 0
    assert len(model["calibration_source_sha256"]) == 3


def test_phase_model_abstains_without_support_or_stability():
    completed = [bind_phase_observation(_sample(i), _profile(_digest(i)), backend="cuda_process")
                 for i in range(3)]
    args = dict(target_job_signature="target-job", target_source_sha256=_digest(99),
                target_profile=_profile(_digest(99)), hardware_key="a10g-host",
                backend="cuda_process", now=NOW)
    assert phase_model_from_completed(**args, completed=completed[:2]) is None
    outlier = bind_phase_observation(_sample(3, finish=20.0),
                                     _profile(_digest(3)), backend="cuda_process")
    assert phase_model_from_completed(**args, completed=completed[:2] + [outlier]) is None
    wrong_graph = {**completed[2], "fingerprint_exact": "different"}
    assert phase_model_from_completed(**args, completed=completed[:2] + [wrong_graph]) is None
    stale = {**completed[2], "observed_at": "2026-11-21T20:00:00+00:00"}
    assert phase_model_from_completed(**args, completed=completed[:2] + [stale]) is None
    with pytest.raises(ValueError, match="bound"):
        bind_phase_observation(_sample(4), _profile(_digest(5)), backend="cuda_process")
