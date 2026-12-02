"""CPU-only tests for opt-in production dispatch and container memory reading."""

from pathlib import Path
from types import SimpleNamespace
from hashlib import sha256
import time

import pytest

from localml_scheduler.config import GpuSchedulerSettings, SchedulerSettings
from localml_scheduler.domain import JobStatus, PackingSpec, TrainingJob
from localml_scheduler.scheduler.service import SchedulerService
from localml_scheduler.scheduler.v511_production_bridge import V511ProductionBridge
from localml_scheduler.scheduler.v511_production_admission import ResourceSnapshot
from localml_scheduler.scheduler.v511_production_dispatch import (
    V511ProductionDispatchMixin, host_memory_mib,
)
from localml_scheduler.scheduler.v511_training_evidence import TrainingEvidenceMismatch


def _job(source: Path, sequence: int) -> TrainingJob:
    job = TrainingJob.create(
        runner_target="builtins.print", baseline_model_id="generated",
        baseline_model_path=str(source), packing=PackingSpec(eligible=True),
    )
    job.queue_sequence = sequence
    return job


class _FakeService(V511ProductionDispatchMixin):
    def __init__(self, bridge, jobs):
        self._v511_bridge = bridge
        self._v511_blocked = False
        self._v511_last_hold = None
        self._next_gpu_dispatch_attempt_at = 0.0
        self.queued = list(jobs)
        self.active = []
        self.terminal = []
        self.plans = []
        self.events = []
        self.errors = []
        sample = SimpleNamespace(memory_used_mb=0, memory_total_mb=40_000)
        self.telemetry_sampler = SimpleNamespace(sample=lambda: sample)
        self.store = SimpleNamespace(
            hardware_key=lambda: "a100-40gb",
            get_job=lambda job_id: next((job for job in [*self.queued, *self.active, *self.terminal]
                                         if job.job_id == job_id), None),
        )
        self.settings = SimpleNamespace(gpu_scheduler=SimpleNamespace(
            parallel_job_cap=3, packing_backend="cuda_process"))
        self.supervisor = SimpleNamespace(available_backends=lambda: {
            "exclusive": True, "cuda_process": True})
        self.event_logger = SimpleNamespace(emit=lambda kind, **kwargs: self.events.append((kind, kwargs)))
        self.logger = SimpleNamespace(error=lambda *args: self.errors.append(args))

    def _supervisor_active_job_ids(self):
        return [job.job_id for job in self.active]

    def _active_jobs(self):
        return list(self.active)

    def _runnable_jobs(self):
        return list(self.queued)

    def _dispatch_plan(self, plan):
        self.plans.append(plan)
        return True


def test_explicit_v511_configuration_and_campaign_identity():
    mode = GpuSchedulerSettings(scheduler_decision_mode="adaptive_fifo_v511",
                                v511_campaign_id="petfinder-mlevolve", parallel_job_cap=3)
    assert mode.to_dict()["v511_campaign_id"] == "petfinder-mlevolve"
    with pytest.raises(ValueError, match="distinct campaign ID"):
        GpuSchedulerSettings(scheduler_decision_mode="adaptive_fifo_v511", parallel_job_cap=3)
    assert GpuSchedulerSettings(scheduler_decision_mode="adaptive_fifo_v511",
                                v511_campaign_id="petfinder", parallel_job_cap=6).parallel_job_cap == 6
    with pytest.raises(ValueError, match="one-to-six"):
        GpuSchedulerSettings(scheduler_decision_mode="adaptive_fifo_v511",
                             v511_campaign_id="petfinder", parallel_job_cap=7)


def test_cgroup_memory_preferred_over_host(tmp_path):
    cgroup = tmp_path / "cgroup"
    cgroup.mkdir()
    (cgroup / "memory.max").write_text(str(32 * 1024 * 1024))
    (cgroup / "memory.current").write_text(str(3 * 1024 * 1024))
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal: 64000 kB\nMemAvailable: 63000 kB\n")
    assert host_memory_mib(cgroup, meminfo) == (3, 32)


def test_isolated_runner_uses_shared_host_memory(tmp_path, monkeypatch):
    cgroup = tmp_path / "cgroup"
    cgroup.mkdir()
    (cgroup / "memory.max").write_text(str(3 * 1024 * 1024))
    (cgroup / "memory.current").write_text(str(2 * 1024 * 1024))
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal: 15728640 kB\nMemAvailable: 12582912 kB\n")
    monkeypatch.setenv("LIGHTNING_CANDIDATE_RUNNER_SOCKET", "/run/runner/runner.sock")
    assert host_memory_mib(cgroup, meminfo) == (3_072, 15_360)


def test_service_dispatches_first_generated_job_and_holds_next_opaque(tmp_path, monkeypatch):
    source = tmp_path / "generated.py"
    source.write_text("print('generated')\n")
    first, second = _job(source, 1), _job(source, 2)
    bridge = V511ProductionBridge(campaign_id="petfinder-mlevolve", state_dir=tmp_path / "bridge")
    service = _FakeService(bridge, [second, first])
    monkeypatch.setattr(
        "localml_scheduler.scheduler.v511_production_dispatch.host_memory_mib",
        lambda: (0, 64_000),
    )
    service._dispatch_pending_work()
    assert len(service.plans) == 1
    assert service.plans[0].job_ids == (first.job_id,)
    assert service.plans[0].mode == "exclusive"
    assert first.job_id in bridge.controller._launched
    service.queued = [second]
    service.active = [first]
    service._dispatch_pending_work()
    assert len(service.plans) == 1
    assert any(kind == "v511_admission_held" for kind, _ in service.events)


def test_dispatch_reconciles_resource_bound_n_without_admitting_third(tmp_path, monkeypatch):
    source = tmp_path / "generated.py"
    source.write_text("print('generated')\n")
    first, second, head = (_job(source, index) for index in (1, 2, 3))
    bridge = V511ProductionBridge(campaign_id="resource-bound-dispatch", state_dir=tmp_path / "bridge")
    service = _FakeService(bridge, [first, second, head])
    monkeypatch.setenv("LIGHTNING_V511_OPAQUE_GPU_MIB", "6000")
    monkeypatch.setenv("LIGHTNING_V511_OPAQUE_HOST_MIB", "3584")
    host_used = [0]
    monkeypatch.setattr("localml_scheduler.scheduler.v511_production_dispatch.host_memory_mib",
                        lambda: (host_used[0], 16_000))
    service._dispatch_pending_work()
    assert len(service.plans) == 1
    service.queued, service.active = [second, head], [first]
    first.metadata["placement_backend"] = "cuda_process"
    service._dispatch_pending_work()
    assert len(service.plans) == 2
    service.queued, service.active = [head], [first, second]
    second.metadata["placement_backend"] = "cuda_process"
    host_used[0] = 4_000
    service._dispatch_pending_work()
    assert len(service.plans) == 2
    assert bridge.controller.admission_limit == 2
    assert any(kind == "v511_operator_resource_target_adjusted" for kind, _ in service.events)
    assert bridge.decide(
        queued=[head], active=[first, second],
        snapshot=ResourceSnapshot(0, 40_000, 4_000, 16_000, time.monotonic()),
        max_parallel=3, hardware_key="a100-40gb", packing_backend="cuda_process",
        backend_available={"exclusive": True, "cuda_process": True},
        trusted_reservations={}, opaque_envelope_mib=(6_000, 3_584),
    ).reason == "controller_capacity"


def test_prepared_profile_is_forwarded_to_controller_observation(tmp_path, monkeypatch):
    source = tmp_path / "generated.py"
    source.write_text("print('generated')\n")
    job = _job(source, 1)
    bridge = V511ProductionBridge(campaign_id="prepared-profile", state_dir=tmp_path / "bridge")
    service = _FakeService(bridge, [job])
    prepared = {job.job_id: {"kind": "predicted_workload"}}
    service._v511_profiles = SimpleNamespace(observe=lambda jobs: prepared)
    observed = []
    original = bridge.observe

    def record(**kwargs):
        observed.append(kwargs["profiles"])
        return original(**{**kwargs, "profiles": {}})

    bridge.observe = record
    monkeypatch.setattr(
        "localml_scheduler.scheduler.v511_production_dispatch.host_memory_mib",
        lambda: (0, 64_000),
    )
    service._dispatch_pending_work()
    assert observed == [prepared]


def test_separate_predictor_memory_advisory_vetoes_packing_without_becoming_a_bound(tmp_path, monkeypatch):
    source = tmp_path / "generated.py"
    source.write_text("print('generated')\n")
    job = _job(source, 1)
    job.metadata["v511_declared_source_sha256"] = sha256(source.read_bytes()).hexdigest()
    bridge = V511ProductionBridge(campaign_id="prepared-memory", state_dir=tmp_path / "bridge")
    service = _FakeService(bridge, [job])
    service._v511_profiles = SimpleNamespace(observe=lambda jobs: {job.job_id: {
        "v511_fingerprint": {"schema": "fifo_training_fingerprint_v1"},
        "v511_reservation_mib": 6_001.2,
        "v511_source_sha256": job.metadata["v511_declared_source_sha256"],
        "v511_reservation_basis": "predicted_allocated_plus_max_256MiB_10pct_or_measured_startup",
    }})
    original_observe = bridge.observe
    monkeypatch.setattr(bridge, "observe", lambda **kwargs: original_observe(
        **{**kwargs, "profiles": {}},
    ))
    monkeypatch.setenv("LIGHTNING_V511_OPAQUE_GPU_MIB", "6000")
    monkeypatch.setenv("LIGHTNING_V511_OPAQUE_HOST_MIB", "3584")
    monkeypatch.setattr(
        "localml_scheduler.scheduler.v511_production_dispatch.host_memory_mib",
        lambda: (0, 64_000),
    )
    service._dispatch_pending_work()
    assert service.plans, (service.errors, service.events)
    decision = service.plans[0].objective_breakdown["v511_admission"]
    assert service.plans[0].mode == "exclusive"
    assert decision["reason"] == "predicted_memory_requires_solo"
    assert decision["gpu_memory_advisory_mib"] == 6_002
    assert decision["gpu_reservation_mib"] is None
    assert decision["reservation_source"] == "predictor_advisory_veto"


def test_dispatch_stamps_backend_on_copied_jobs_for_phase_validation(tmp_path, monkeypatch):
    source = tmp_path / "generated.py"
    source.write_text("print('generated')\n")
    job = _job(source, 1)
    bridge = V511ProductionBridge(campaign_id="phase-backend", state_dir=tmp_path / "bridge")
    service = _FakeService(bridge, [job])
    observed = []
    original = bridge.observe

    def capture(**kwargs):
        observed.extend(kwargs["queued"])
        return original(**kwargs)

    monkeypatch.setattr(bridge, "observe", capture)
    monkeypatch.setattr(
        "localml_scheduler.scheduler.v511_production_dispatch.host_memory_mib",
        lambda: (0, 64_000),
    )
    service._dispatch_pending_work()
    assert observed[0].metadata["v51_backend"] == "cuda_process"
    assert "v51_backend" not in job.metadata


def test_service_dispatches_two_fifo_jobs_with_operator_envelope(tmp_path, monkeypatch):
    source = tmp_path / "generated.py"
    source.write_text("print('generated')\n")
    first, second = _job(source, 1), _job(source, 2)
    bridge = V511ProductionBridge(campaign_id="petfinder-bounded", state_dir=tmp_path / "bridge")
    service = _FakeService(bridge, [second, first])
    service.settings.gpu_scheduler.parallel_job_cap = 6
    monkeypatch.setenv("LIGHTNING_V511_OPAQUE_GPU_MIB", "6000")
    monkeypatch.setenv("LIGHTNING_V511_OPAQUE_HOST_MIB", "3584")
    monkeypatch.setattr(
        "localml_scheduler.scheduler.v511_production_dispatch.host_memory_mib",
        lambda: (1_000, 15_360),
    )
    service.telemetry_sampler = SimpleNamespace(sample=lambda: SimpleNamespace(
        memory_used_mb=500, memory_total_mb=23_028))
    service._dispatch_pending_work()
    assert service.plans[0].job_ids == (first.job_id,)
    assert service.plans[0].mode == "stack_anchor"
    first.metadata["placement_backend"] = "cuda_process"
    service.queued = [second]
    service.active = [first]
    service._dispatch_pending_work()
    assert service.plans[1].job_ids == (second.job_id,)
    assert service.plans[1].mode == "concurrent_group"


def test_terminal_receipt_reaches_controller_with_verified_finish_time(tmp_path, monkeypatch):
    source = tmp_path / "generated.py"
    source.write_text("print('generated')\n")
    first, second = _job(source, 1), _job(source, 2)
    bridge = V511ProductionBridge(campaign_id="petfinder-completions", state_dir=tmp_path / "bridge")
    service = _FakeService(bridge, [first, second])
    monkeypatch.setattr(
        "localml_scheduler.scheduler.v511_production_dispatch.host_memory_mib",
        lambda: (0, 64_000),
    )
    service._dispatch_pending_work()
    first.mark_status(JobStatus.COMPLETED)
    service.terminal = [first]
    service.queued = [second]
    observed = []
    original = bridge.observe

    def capture(**kwargs):
        observed.append(kwargs)
        return original(**kwargs)

    monkeypatch.setattr(bridge, "observe", capture)
    service._dispatch_pending_work()
    assert observed
    assert observed[0]["terminal_job_ids"] == {first.job_id}
    assert observed[0]["completed_job_ids"][first.job_id] > 0
    assert not service._v511_blocked


def test_opt_in_live_training_receipt_reaches_bridge_without_mutating_store(tmp_path, monkeypatch):
    source = tmp_path / "generated.py"
    source.write_text("print('generated')\n")
    first, second = _job(source, 1), _job(source, 2)
    bridge = V511ProductionBridge(campaign_id="petfinder-training-receipts", state_dir=tmp_path / "bridge")
    service = _FakeService(bridge, [first, second])
    monkeypatch.setattr(
        "localml_scheduler.scheduler.v511_production_dispatch.host_memory_mib",
        lambda: (0, 64_000),
    )
    service._dispatch_pending_work()
    service.queued = [second]
    service.active = [first]
    monkeypatch.setenv("LIGHTNING_V511_PAIRED_TRAINING_EVIDENCE", "1")
    monkeypatch.setattr(
        "localml_scheduler.scheduler.v511_production_dispatch.source_bound_training_snapshot",
        lambda job: job.copy(metadata={**job.metadata, "runtime_global_step": 7}),
    )
    observed = []
    original = bridge.observe

    def capture(**kwargs):
        observed.append(kwargs)
        return original(**kwargs)

    monkeypatch.setattr(bridge, "observe", capture)
    service._dispatch_pending_work()
    assert observed[0]["active"][0].metadata["runtime_global_step"] == 7
    assert "runtime_global_step" not in first.metadata


def test_terminal_phase_receipt_uses_private_runner_identity_and_operator_bounds(tmp_path, monkeypatch):
    source = tmp_path / "generated.py"
    source.write_text("print('generated')\n")
    first, second = _job(source, 1), _job(source, 2)
    first.metadata["node_id"] = "a" * 32
    bridge = V511ProductionBridge(campaign_id="petfinder-phase-path", state_dir=tmp_path / "bridge")
    service = _FakeService(bridge, [first, second])
    monkeypatch.setattr(
        "localml_scheduler.scheduler.v511_production_dispatch.host_memory_mib",
        lambda: (0, 64_000),
    )
    service._dispatch_pending_work()
    assert service.plans[0].job_ids == (first.job_id,)
    first.mark_status(JobStatus.COMPLETED)
    service.terminal = [first]
    service.queued = [second]
    service._v511_profiles = SimpleNamespace(observe=lambda jobs: {first.job_id: {"profile": "ready"}})
    observed = []

    class PhaseEvidence:
        def observe_terminal(self, job, profile, **kwargs):
            observed.append((job.job_id, profile, kwargs))
            return True

        def decorate(self, jobs, profiles, **kwargs):
            return list(jobs)

    service._v511_phase_evidence = PhaseEvidence()
    monkeypatch.setattr(
        "localml_scheduler.scheduler.v511_production_dispatch.source_bound_training_snapshot",
        lambda job: job,
    )
    monkeypatch.setenv("LIGHTNING_V511_PAIRED_TRAINING_EVIDENCE", "1")
    monkeypatch.setenv("LIGHTNING_CANDIDATE_RUNNER_SOCKET", "/run/runner/runner.sock")
    monkeypatch.setenv("LIGHTNING_V511_CANDIDATE_IMAGE_SHA256", "sha256:" + "b" * 64)
    monkeypatch.setenv("LIGHTNING_V511_OPAQUE_GPU_MIB", "6000")
    monkeypatch.setenv("LIGHTNING_V511_OPAQUE_HOST_MIB", "3584")
    service._dispatch_pending_work()
    assert observed == [(first.job_id, {"profile": "ready"}, {
        "hardware_key": "a100-40gb",
        "backend": "cuda_process",
        "memory_receipt_path": Path("/run/runner/evidence") / ("a" * 32 + ".json"),
        "image_sha256": "sha256:" + "b" * 64,
        "operator_envelope_mib": (6000, 3584),
    })]
    assert any(kind == "v511_completion_and_memory_observed" for kind, _ in service.events)


def test_live_loader_mismatch_blocks_further_dispatch(tmp_path, monkeypatch):
    source = tmp_path / "generated.py"
    source.write_text("print('generated')\n")
    first, second = _job(source, 1), _job(source, 2)
    bridge = V511ProductionBridge(campaign_id="petfinder-mismatch", state_dir=tmp_path / "bridge")
    service = _FakeService(bridge, [first, second])
    monkeypatch.setattr(
        "localml_scheduler.scheduler.v511_production_dispatch.host_memory_mib",
        lambda: (0, 64_000),
    )
    service._dispatch_pending_work()
    assert len(service.plans) == 1
    service.queued = [second]
    service.active = [first]
    monkeypatch.setenv("LIGHTNING_V511_PAIRED_TRAINING_EVIDENCE", "1")

    def mismatch(_job):
        raise TrainingEvidenceMismatch("CPU loader probe disagrees with live update plan")

    monkeypatch.setattr(
        "localml_scheduler.scheduler.v511_production_dispatch.source_bound_training_snapshot",
        mismatch,
    )
    service._dispatch_pending_work()
    assert service._v511_blocked
    assert len(service.plans) == 1
    assert any(kind == "v511_training_evidence_mismatch" for kind, _ in service.events)


def test_real_service_constructor_selects_opt_in_controller_without_gpu_work(tmp_path):
    settings = SchedulerSettings(
        runtime_root=tmp_path / "runtime",
        gpu_scheduler={"scheduler_decision_mode": "adaptive_fifo_v511",
                       "v511_campaign_id": "petfinder-mlmaster-50",
                       "parallel_job_cap": 3},
        graph_db={"enabled": False}, hardware_feature_db={"enabled": False},
    )
    store = SimpleNamespace(hardware_profile=lambda: SimpleNamespace(
        gpu_name="NVIDIA A100-SXM4-80GB", total_vram_mb=80_000))
    service = SchedulerService(
        settings, store=store, supervisor=SimpleNamespace(),
        telemetry_sampler=SimpleNamespace(close=lambda: None),
    )
    assert isinstance(service._v511_bridge, V511ProductionBridge)
    assert service._v511_bridge.campaign_id == "petfinder-mlmaster-50"
    assert service._v511_bridge.controller.initial_hardware_alpha == 5
