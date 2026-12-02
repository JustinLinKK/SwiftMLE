"""CPU-only contract checks for the unintegrated v5.1.1 admission gate."""

from hashlib import sha256
import time

import pytest

from localml_scheduler.domain import PackingSpec, TrainingJob
from localml_scheduler.scheduler.v511_production_admission import (
    PreparedMemoryAdvisory, ResourceSnapshot, VerifiedReservation,
    decide_admission,
)


def _job(source, sequence, *, priority=0, metadata=None):
    job = TrainingJob.create(
        runner_target="builtins.print", baseline_model_id="generated",
        baseline_model_path=str(source), packing=PackingSpec(eligible=True),
        priority=priority, metadata=metadata or {},
    )
    job.queue_sequence = sequence
    return job


def _decide(queued, active=(), *, gpu_used=0, host_used=0, alpha=3, trusted=None):
    return decide_admission(
        queued=list(queued), active=list(active),
        snapshot=ResourceSnapshot(gpu_used, 40_000, host_used, 64_000, time.monotonic()),
        controller_alpha=alpha, max_parallel=3, hardware_key="a100-40gb",
        packing_backend="cuda_process",
        backend_available={"exclusive": True, "cuda_process": True},
        trusted_reservations=trusted or {},
    )


def test_fifo_ignores_priority_and_opaque_generated_code_runs_solo(tmp_path):
    source = tmp_path / "generated.py"
    source.write_text("print('generated')\n")
    first = _job(source, 1, priority=-10)
    later = _job(source, 2, priority=100)
    solo = _decide([later, first])
    assert solo.allowed and solo.job_id == first.job_id
    assert solo.reason == "opaque_solo" and solo.backend_name == "exclusive"
    assert _decide([later], [first]).reason == "opaque_candidate_requires_solo"
    assert _decide([first], gpu_used=6_000).reason == "opaque_candidate_requires_idle_resources"


def test_operator_bounded_opaque_jobs_follow_controller_n_fifo(tmp_path):
    source = tmp_path / "generated.py"
    source.write_text("print('generated')\n")
    first, second, third = (_job(source, n) for n in (1, 2, 3))
    envelope = (6_000, 3_584)
    backend = {"exclusive": True, "cuda_process": True}

    def decide(queued, active=(), *, alpha=3, gpu_used=500, host_used=1_000):
        return decide_admission(
            queued=list(queued), active=list(active),
            snapshot=ResourceSnapshot(gpu_used, 23_028, host_used, 15_360, time.monotonic()),
            controller_alpha=alpha, max_parallel=6, hardware_key="a10g",
            packing_backend="cuda_process", backend_available=backend,
            trusted_reservations={}, opaque_envelope_mib=envelope,
        )

    first_decision = decide([third, second, first])
    assert first_decision.allowed and first_decision.job_id == first.job_id
    assert first_decision.plan_mode == "stack_anchor"
    assert first_decision.reservation_source == "operator_opaque_envelope"
    first.metadata["placement_backend"] = "cuda_process"
    second_decision = decide([third, second], [first], gpu_used=2_000, host_used=4_000)
    assert second_decision.allowed and second_decision.job_id == second.job_id
    assert second_decision.plan_mode == "concurrent_group"
    second.metadata["placement_backend"] = "cuda_process"
    assert decide([third], [first, second], gpu_used=5_000, host_used=7_000).reason == "operator_envelope_exceeds_budget"
    assert decide([second], [first], alpha=1).reason == "controller_capacity"


def test_prepared_predictor_memory_only_vetoes_operator_bounded_packing(tmp_path):
    source = tmp_path / "generated.py"
    source.write_text("print('generated')\n")
    first, second = (_job(source, n) for n in (1, 2))
    source_sha = sha256(source.read_bytes()).hexdigest()
    envelope = (6_000, 3_584)

    def decide(queued, active=(), *, predicted=5_000, resident_predicted=None,
               gpu_used=500):
        advisories = {job.job_id: PreparedMemoryAdvisory(source_sha, "a10g", predicted)
                      for job in queued}
        advisories.update({job.job_id: PreparedMemoryAdvisory(
            source_sha, "a10g", resident_predicted or predicted) for job in active})
        return decide_admission(
            queued=list(queued), active=list(active),
            snapshot=ResourceSnapshot(gpu_used, 23_028, 1_000, 15_360, time.monotonic()),
            controller_alpha=3, max_parallel=8, hardware_key="a10g",
            packing_backend="cuda_process",
            backend_available={"exclusive": True, "cuda_process": True},
            trusted_reservations={}, opaque_envelope_mib=envelope,
            prepared_memory_advisories=advisories,
        )

    under = decide([first])
    assert under.allowed and under.reservation_source == "operator_opaque_envelope"
    assert under.gpu_reservation_mib == 6_000
    assert under.gpu_memory_advisory_mib == 5_000
    over = decide([first], predicted=6_001)
    assert over.allowed and over.plan_mode == "exclusive"
    assert over.reason == "predicted_memory_requires_solo"
    assert decide([first], predicted=6_001, gpu_used=3_000).reason == "predicted_memory_requires_idle_resources"
    first.metadata["placement_backend"] = "cuda_process"
    assert decide([second], [first], predicted=6_001).reason == "predicted_memory_exceeds_operator_envelope"
    assert decide([second], [first], resident_predicted=6_001).reason == "predicted_resident_memory_prevents_packing"
    source.write_text("print('changed')\n")
    with pytest.raises(ValueError, match="source differs"):
        decide([second])


def test_operator_envelope_must_be_explicit_and_valid(tmp_path):
    source = tmp_path / "generated.py"
    source.write_text("print('generated')\n")
    job = _job(source, 1)
    with pytest.raises(ValueError, match="operator opaque resource envelope"):
        decide_admission(
            queued=[job], active=[],
            snapshot=ResourceSnapshot(0, 23_028, 0, 15_360, time.monotonic()),
            controller_alpha=3, max_parallel=6, hardware_key="a10g",
            packing_backend="cuda_process", backend_available={"exclusive": True},
            trusted_reservations={}, opaque_envelope_mib=(0, 3_584),
        )


def test_source_bound_packing_respects_gpu_budget_and_backend(tmp_path):
    source = tmp_path / "generated.py"
    source.write_text("print('generated')\n")
    first = _job(source, 1)
    second = _job(source, 2)
    receipt = VerifiedReservation(sha256(source.read_bytes()).hexdigest(), "a100-40gb", 10_000, 6_000)
    trusted = {first.job_id: receipt, second.job_id: receipt}
    first.metadata["placement_backend"] = "cuda_process"
    fit = _decide([second], [first], gpu_used=12_000, host_used=8_000, trusted=trusted)
    assert fit.allowed and fit.plan_mode == "concurrent_group"
    assert fit.gpu_reservation_mib == 10_000
    assert _decide([second], [first], gpu_used=30_000, trusted=trusted).reason == "source_bound_reservation_exceeds_budget"
    first.metadata["placement_backend"] = "exclusive"
    assert _decide([second], [first], trusted=trusted).reason == "compatible_packing_backend_unavailable"


def test_candidate_supplied_reservation_is_ignored_and_changed_source_fails(tmp_path):
    source = tmp_path / "generated.py"
    source.write_text("print('generated')\n")
    job = _job(source, 1, metadata={
        "v511_source_sha256": sha256(source.read_bytes()).hexdigest(),
        "v511_reservation_hardware_key": "a100-40gb",
        "v511_gpu_reservation_mib": 1,
        "v511_host_reservation_mib": 1,
    })
    assert _decide([job]).reason == "opaque_solo"
    receipt = VerifiedReservation(sha256(source.read_bytes()).hexdigest(), "a100-40gb", 10_000, 6_000)
    source.write_text("print('changed')\n")
    with pytest.raises(ValueError, match="source differs"):
        _decide([job], trusted={job.job_id: receipt})


def test_invalid_snapshot_and_duplicate_order_rejected(tmp_path):
    source = tmp_path / "generated.py"
    source.write_text("print('generated')\n")
    with pytest.raises(ValueError, match="capacity"):
        ResourceSnapshot(40_001, 40_000, 0, 64_000, time.monotonic())
    with pytest.raises(ValueError, match="acceptance order"):
        _decide([_job(source, 1), _job(source, 1)])


def test_stale_resource_sample_and_wrong_hardware_fail_closed(tmp_path):
    source = tmp_path / "generated.py"
    source.write_text("print('generated')\n")
    job = _job(source, 1)
    with pytest.raises(ValueError, match="stale"):
        decide_admission(
            queued=[job], active=[],
            snapshot=ResourceSnapshot(0, 40_000, 0, 64_000, time.monotonic() - 3),
            controller_alpha=3, max_parallel=3, hardware_key="a100-40gb",
            packing_backend="cuda_process", backend_available={"exclusive": True},
            trusted_reservations={},
        )
    mismatched = VerifiedReservation(sha256(source.read_bytes()).hexdigest(), "a100-80gb", 10_000, 6_000)
    with pytest.raises(ValueError, match="invalid v5.1.1"):
        _decide([job], trusted={job.job_id: mismatched})


def test_packing_ineligible_candidate_still_runs_exclusively(tmp_path):
    source = tmp_path / "generated.py"
    source.write_text("print('generated')\n")
    first = _job(source, 1)
    second = _job(source, 2)
    first.packing.eligible = False
    solo = _decide([first])
    assert solo.allowed and solo.reason == "packing_ineligible_solo"
    assert solo.backend_name == "exclusive"
    assert _decide([first], [second]).reason == "packing_ineligible_requires_solo"
