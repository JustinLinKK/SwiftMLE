"""Controller lifecycle checks without a local graphics processing unit run."""

import time

import pytest

from localml_scheduler.domain import PackingSpec, TrainingJob
from localml_scheduler.scheduler.v511_production_admission import ResourceSnapshot
from localml_scheduler.scheduler.v511_production_bridge import V511ProductionBridge


def _job(source, sequence):
    job = TrainingJob.create(
        runner_target="builtins.print", baseline_model_id="generated",
        baseline_model_path=str(source), packing=PackingSpec(eligible=True),
    )
    job.queue_sequence = sequence
    return job


def _sample():
    return ResourceSnapshot(0, 40_000, 0, 64_000, time.monotonic())


def test_fifo_launch_receipt_restores_and_opaque_next_job_waits(tmp_path):
    source = tmp_path / "generated.py"
    source.write_text("print('generated')\n")
    first, second = _job(source, 1), _job(source, 2)
    state_dir = tmp_path / "bridge"
    bridge = V511ProductionBridge(campaign_id="petfinder-mlevolve-50", state_dir=state_dir)
    bridge.observe(queued=[first, second], active=[], gpu_sample={"used_mib": 0, "total_mib": 40_000}, hardware_key="a100-40gb", terminal_job_ids=set())
    decision = bridge.decide(
        queued=[second, first], active=[], snapshot=_sample(), max_parallel=3,
        hardware_key="a100-40gb", packing_backend="cuda_process",
        backend_available={"exclusive": True, "cuda_process": True}, trusted_reservations={},
    )
    assert decision.allowed and decision.job_id == first.job_id
    with pytest.raises(ValueError, match="FIFO head"):
        bridge.on_worker_launched(second.job_id)
    bridge.on_worker_launched(first.job_id)
    restored = V511ProductionBridge(campaign_id="petfinder-mlevolve-50", state_dir=state_dir)
    restored.observe(queued=[second], active=[first], gpu_sample={"used_mib": 1000, "total_mib": 40_000}, hardware_key="a100-40gb", terminal_job_ids=set())
    hold = restored.decide(
        queued=[second], active=[first], snapshot=_sample(), max_parallel=3,
        hardware_key="a100-40gb", packing_backend="cuda_process",
        backend_available={"exclusive": True, "cuda_process": True}, trusted_reservations={},
    )
    assert not hold.allowed and hold.reason == "opaque_candidate_requires_solo"


def test_unreconciled_worker_blocks_a_fresh_bridge(tmp_path):
    source = tmp_path / "generated.py"
    source.write_text("print('generated')\n")
    job = _job(source, 1)
    bridge = V511ProductionBridge(campaign_id="petfinder-mlmaster-50", state_dir=tmp_path / "bridge")
    with pytest.raises(ValueError, match="durable v5.1.1 launch receipt"):
        bridge.observe(queued=[], active=[job], gpu_sample={"used_mib": 1000, "total_mib": 40_000}, hardware_key="a100-40gb", terminal_job_ids=set())


def test_queue_change_after_observation_requires_new_controller_tick(tmp_path):
    source = tmp_path / "generated.py"
    source.write_text("print('generated')\n")
    first, second = _job(source, 1), _job(source, 2)
    bridge = V511ProductionBridge(campaign_id="petfinder-fifo", state_dir=tmp_path / "bridge")
    bridge.observe(queued=[first], active=[], gpu_sample={"used_mib": 0, "total_mib": 40_000}, hardware_key="a100-40gb", terminal_job_ids=set())
    with pytest.raises(ValueError, match="queue changed"):
        bridge.decide(
            queued=[first, second], active=[], snapshot=_sample(), max_parallel=3,
            hardware_key="a100-40gb", packing_backend="cuda_process",
            backend_available={"exclusive": True}, trusted_reservations={},
        )
    bridge.on_worker_launched(first.job_id)
    with pytest.raises(ValueError, match="runnable queue still contains"):
        bridge.observe(queued=[first], active=[], gpu_sample={"used_mib": 0, "total_mib": 40_000}, hardware_key="a100-40gb", terminal_job_ids={first.job_id})


def test_ambiguous_fifo_sequence_is_rejected_before_state_is_persisted(tmp_path):
    source = tmp_path / "generated.py"
    source.write_text("print('generated')\n")
    bridge = V511ProductionBridge(campaign_id="petfinder-unique", state_dir=tmp_path / "bridge")
    with pytest.raises(ValueError, match="ambiguous durable FIFO"):
        bridge.observe(
            queued=[_job(source, 1), _job(source, 1)], active=[],
            gpu_sample={"used_mib": 0, "total_mib": 40_000}, hardware_key="a100-40gb",
            terminal_job_ids=set(),
        )
    assert not bridge.state_path.exists()


def test_missing_worker_after_restart_blocks_next_launch(tmp_path):
    source = tmp_path / "generated.py"
    source.write_text("print('generated')\n")
    first, second = _job(source, 1), _job(source, 2)
    state_dir = tmp_path / "bridge"
    bridge = V511ProductionBridge(campaign_id="petfinder-restart", state_dir=state_dir)
    bridge.observe(queued=[first, second], active=[], gpu_sample={"used_mib": 0, "total_mib": 40_000},
                   hardware_key="a100-40gb", terminal_job_ids=set())
    bridge.on_worker_launched(first.job_id)
    restored = V511ProductionBridge(campaign_id="petfinder-restart", state_dir=state_dir)
    with pytest.raises(ValueError, match="verified active or terminal"):
        restored.observe(queued=[second], active=[], gpu_sample={"used_mib": 0, "total_mib": 40_000},
                         hardware_key="a100-40gb", terminal_job_ids=set())
    restored.observe(queued=[second], active=[], gpu_sample={"used_mib": 0, "total_mib": 40_000},
                     hardware_key="a100-40gb", terminal_job_ids={first.job_id})


def test_operator_resource_hold_lowers_unreachable_n_and_restores(tmp_path):
    source = tmp_path / "generated.py"
    source.write_text("print('generated')\n")
    first, second, head = (_job(source, index) for index in (1, 2, 3))
    state_dir = tmp_path / "bridge"
    bridge = V511ProductionBridge(campaign_id="petfinder-resource-bound", state_dir=state_dir)
    sample = {"used_mib": 3_000, "total_mib": 23_028}
    bridge.observe(queued=[first, second, head], active=[], gpu_sample=sample,
                   hardware_key="a10g", terminal_job_ids=set())
    bridge.on_worker_launched(first.job_id)
    bridge.observe(queued=[second, head], active=[first], gpu_sample=sample,
                   hardware_key="a10g", terminal_job_ids=set())
    bridge.on_worker_launched(second.job_id)
    first.metadata["placement_backend"] = "cuda_process"
    second.metadata["placement_backend"] = "cuda_process"
    bridge.observe(queued=[head], active=[first, second], gpu_sample=sample,
                   hardware_key="a10g", terminal_job_ids=set())
    arguments = dict(queued=[head], active=[first, second],
                     snapshot=ResourceSnapshot(3_000, 23_028, 4_000, 16_000,
                                               time.monotonic()),
                     max_parallel=8, hardware_key="a10g", packing_backend="cuda_process",
                     backend_available={"exclusive": True, "cuda_process": True},
                     trusted_reservations={}, opaque_envelope_mib=(6_000, 3_584))
    probe = bridge.inspect_operator_resource_limit(**arguments)
    assert not probe.allowed and probe.reason == "operator_envelope_exceeds_budget"
    assert bridge.observe_operator_resource_hold(probe)
    assert bridge.controller.admission_limit == 2
    assert bridge.controller.events[-1]["reason"] == "verified_operator_resource_cap"
    restored = V511ProductionBridge(campaign_id="petfinder-resource-bound", state_dir=state_dir)
    assert restored.controller.admission_limit == 2
    assert restored.controller._resource_veto_until > time.monotonic()
    restored.observe(queued=[head], active=[first, second], gpu_sample=sample,
                     hardware_key="a10g", terminal_job_ids=set())
    assert restored.decide(**{**arguments, "snapshot": ResourceSnapshot(
        3_000, 23_028, 4_000, 16_000, time.monotonic())}).reason == "controller_capacity"
    with pytest.raises(ValueError, match="exact FIFO/resource proof"):
        restored.controller.observe_operator_resource_hold(
            now=time.monotonic(), head_id=second.job_id, resident_count=2,
            evidence=probe.to_dict())
