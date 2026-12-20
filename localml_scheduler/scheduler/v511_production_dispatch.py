"""Opt-in v5.1.1 dispatch for one generated-code campaign on one GPU."""

from __future__ import annotations

from pathlib import Path
import math
import os
import time

from ..domain import parse_timestamp
from .planner_types import DispatchPlan
from .v511_production_admission import ResourceSnapshot
from .v511_production_admission import PreparedMemoryAdvisory
from .v511_phase_evidence import V511PhaseEvidence
from .v511_training_evidence import TrainingEvidenceMismatch, source_bound_training_snapshot


def host_memory_mib(cgroup_root: Path = Path("/sys/fs/cgroup"),
                    meminfo_path: Path = Path("/proc/meminfo")) -> tuple[int, int]:
    """Read the container limit when present; retain reclaimable cache as used."""
    maximum = cgroup_root / "memory.max"
    current = cgroup_root / "memory.current"
    # Isolated workers have separate cgroups. The controller's own 3 GiB
    # cgroup does not describe the physical host shared with those workers.
    isolated_workers = bool(os.environ.get("LIGHTNING_CANDIDATE_RUNNER_SOCKET"))
    if not isolated_workers and maximum.is_file() and current.is_file():
        limit = maximum.read_text().strip()
        if limit != "max":
            total_bytes, used_bytes = int(limit), int(current.read_text().strip())
            if total_bytes <= 0 or not 0 <= used_bytes <= total_bytes:
                raise ValueError("invalid cgroup memory sample")
            return (used_bytes + 1024 * 1024 - 1) // (1024 * 1024), total_bytes // (1024 * 1024)
    values = {}
    for line in meminfo_path.read_text().splitlines():
        key, _, raw = line.partition(":")
        if key in {"MemTotal", "MemAvailable"}:
            values[key] = int(raw.split()[0])
    total_kib, available_kib = values["MemTotal"], values["MemAvailable"]
    if total_kib <= 0 or not 0 <= available_kib <= total_kib:
        raise ValueError("invalid host memory sample")
    used_kib = total_kib - available_kib
    return (used_kib + 1023) // 1024, total_kib // 1024


class V511ProductionDispatchMixin:
    """Use the real controller and fail closed when its evidence is incomplete."""

    def _dispatch_pending_work(self) -> None:
        bridge = getattr(self, "_v511_bridge", None)
        if bridge is None:
            return super()._dispatch_pending_work()
        dispatch_cpu = getattr(self, "_dispatch_cpu_pending_work", None)
        if callable(dispatch_cpu):
            dispatch_cpu()
        if getattr(self, "_v511_blocked", False):
            return
        if time.monotonic() < self._next_gpu_dispatch_attempt_at:
            return
        active_ids = set(self._supervisor_active_job_ids())
        active = self._active_jobs()
        if os.environ.get("LIGHTNING_V511_PAIRED_TRAINING_EVIDENCE") == "1":
            observed_active = []
            for job in active:
                try:
                    observed_active.append(source_bound_training_snapshot(job) or job)
                except TrainingEvidenceMismatch as exc:
                    self._v511_blocked = True
                    self.logger.error("v5.1.1 training evidence mismatch: %s", exc)
                    self.event_logger.emit("v511_training_evidence_mismatch", job_id=job.job_id,
                                           payload={"error": str(exc)})
                    return
                except (ValueError, OSError, TypeError, KeyError) as exc:
                    rejected = getattr(self, "_v511_evidence_rejected_ids", set())
                    if job.job_id not in rejected:
                        self.event_logger.emit("v511_training_evidence_rejected", job_id=job.job_id,
                                               payload={"error": type(exc).__name__})
                        rejected.add(job.job_id)
                        self._v511_evidence_rejected_ids = rejected
                    observed_active.append(job)
            active = observed_active
        if len(active) != len(active_ids):
            self._v511_blocked = True
            self.logger.error("v5.1.1 active worker is absent from durable job store")
            return
        queued = [
            job for job in self._runnable_jobs()
            if job.resource_requirements.requires_gpu and job.job_id not in active_ids
        ]
        if not queued and not active:
            return
        terminal_jobs = []
        for job_id in bridge.controller._launched:
            job = self.store.get_job(job_id)
            if job is not None and job.status.is_terminal:
                terminal_jobs.append(job)
        preparation = getattr(self, "_v511_profiles", None)
        all_profiles = (preparation.observe([*queued, *active, *terminal_jobs])
                        if preparation is not None else {})
        live_ids = {job.job_id for job in [*queued, *active]}
        profiles = {job_id: profile for job_id, profile in all_profiles.items()
                    if job_id in live_ids}
        if preparation is not None:
            reported = getattr(self, "_v511_profile_failures_reported", set())
            for job_id, failure in getattr(preparation, "failures", {}).items():
                if job_id not in reported:
                    self.event_logger.emit("v511_profile_preparation_abstained", job_id=job_id,
                                           payload={"reason": failure.get("type", "unknown")})
                    reported.add(job_id)
            self._v511_profile_failures_reported = reported
        sample = self.telemetry_sampler.sample()
        if sample is None or sample.memory_total_mb <= 0:
            return
        try:
            hardware_key = self.store.hardware_key()
            backend = self.settings.gpu_scheduler.packing_backend
            if os.environ.get("LIGHTNING_V511_PAIRED_TRAINING_EVIDENCE") == "1":
                evidence = getattr(self, "_v511_phase_evidence", None)
                if evidence is None:
                    evidence = V511PhaseEvidence()
                    self._v511_phase_evidence = evidence
                gpu_bound = os.environ.get("LIGHTNING_V511_OPAQUE_GPU_MIB", "").strip()
                host_bound = os.environ.get("LIGHTNING_V511_OPAQUE_HOST_MIB", "").strip()
                envelope = ((int(gpu_bound), int(host_bound))
                            if gpu_bound.isdecimal() and host_bound.isdecimal() else None)
                socket_name = os.environ.get("LIGHTNING_CANDIDATE_RUNNER_SOCKET", "").strip()
                evidence_dir = (Path(socket_name).parent / "evidence"
                                if socket_name else None)
                image_sha256 = os.environ.get("LIGHTNING_V511_CANDIDATE_IMAGE_SHA256", "").strip()
                rejected = getattr(self, "_v511_phase_rejected_ids", set())
                for job in terminal_jobs:
                    if job.job_id in rejected:
                        continue
                    try:
                        if evidence.observe_terminal(
                            job, all_profiles.get(job.job_id),
                            hardware_key=hardware_key, backend=backend,
                            memory_receipt_path=(evidence_dir / f"{job.metadata.get('node_id')}.json"
                                                 if evidence_dir is not None else None),
                            image_sha256=image_sha256 or None,
                            operator_envelope_mib=envelope,
                        ):
                            self.event_logger.emit("v511_completion_and_memory_observed",
                                                   job_id=job.job_id,
                                                   payload={"memory_scope": "host_cgroup_limit_and_sampled_gpu_lower_bound"})
                    except (ValueError, TypeError, OSError, KeyError) as exc:
                        rejected.add(job.job_id)
                        self.event_logger.emit("v511_completion_phase_abstained",
                                               job_id=job.job_id,
                                               payload={"reason": type(exc).__name__})
                self._v511_phase_rejected_ids = rejected
                queued = evidence.decorate(queued, profiles, hardware_key=hardware_key,
                                           backend=backend)
                active = evidence.decorate(active, profiles, hardware_key=hardware_key,
                                           backend=backend)
                attached = getattr(self, "_v511_phase_attached_ids", set())
                for job in [*queued, *active]:
                    model = job.metadata.get("feedback_phase_model")
                    if model is not None and job.job_id not in attached:
                        self.event_logger.emit(
                            "v511_completion_phase_model_attached", job_id=job.job_id,
                            payload={"model_role": model.get("model_role"),
                                     "calibration_job_ids": model.get("calibration_job_ids")},
                        )
                        attached.add(job.job_id)
                self._v511_phase_attached_ids = attached
            else:
                queued = [job.copy(metadata={**job.metadata, "v51_backend": backend})
                          for job in queued]
                active = [job.copy(metadata={**job.metadata, "v51_backend": backend})
                          for job in active]
            terminal_ids = set()
            completed_receipts = {}
            for job_id in bridge.controller._launched:
                job = self.store.get_job(job_id)
                if job is not None and job.status.is_terminal:
                    finished_at = parse_timestamp(job.finished_at)
                    if finished_at is None or finished_at.tzinfo is None:
                        raise ValueError("terminal worker lacks an aware finish timestamp")
                    finished_monotonic = finished_at.timestamp() - bridge.controller.wall_offset
                    if (not math.isfinite(finished_monotonic)
                            or finished_monotonic < 0
                            or finished_monotonic > time.monotonic() + 1):
                        raise ValueError("terminal worker has an invalid finish timestamp")
                    terminal_ids.add(job_id)
                    completed_receipts[job_id] = finished_monotonic
            bridge.observe(
                queued=queued, active=active, hardware_key=hardware_key,
                profiles=profiles,
                gpu_sample={"used_mib": sample.memory_used_mb,
                            "total_mib": sample.memory_total_mb},
                terminal_job_ids=terminal_ids,
                completed_job_ids=completed_receipts,
            )
        except (ValueError, TypeError, RuntimeError, OSError, KeyError) as exc:
            self._v511_blocked = True
            self.logger.error("v5.1.1 controller reconciliation failed: %s", exc)
            self.event_logger.emit("v511_reconciliation_failed", payload={"error": str(exc)})
            return
        fresh = self.telemetry_sampler.sample()
        if fresh is None or fresh.memory_total_mb <= 0:
            return
        try:
            used_host, total_host = host_memory_mib()
            opaque_gpu = os.environ.get("LIGHTNING_V511_OPAQUE_GPU_MIB", "").strip()
            opaque_host = os.environ.get("LIGHTNING_V511_OPAQUE_HOST_MIB", "").strip()
            if bool(opaque_gpu) != bool(opaque_host):
                raise ValueError("opaque resource envelope requires GPU and host bounds")
            opaque_envelope = ((int(opaque_gpu), int(opaque_host))
                               if opaque_gpu else None)
            snapshot = ResourceSnapshot(
                fresh.memory_used_mb, fresh.memory_total_mb, used_host, total_host,
                time.monotonic(),
            )
            # The separate predictor may veto unsafe sharing, but its estimate
            # never replaces the operator envelope or becomes a trusted bound.
            memory_advisories = {}
            for job in [*queued, *active]:
                profile = profiles.get(job.job_id)
                if profile is None:
                    continue
                fingerprint = profile.get("v511_fingerprint", {})
                predicted = profile.get("v511_reservation_mib")
                digest = job.metadata.get("v511_declared_source_sha256")
                if (fingerprint.get("schema") != "fifo_training_fingerprint_v1"
                        or not isinstance(digest, str)
                        or profile.get("v511_source_sha256") != digest
                        or profile.get("v511_reservation_basis")
                        != "predicted_allocated_plus_max_256MiB_10pct_or_measured_startup"
                        or type(predicted) not in (int, float)
                        or not math.isfinite(predicted) or predicted <= 0):
                    continue
                memory_advisories[job.job_id] = PreparedMemoryAdvisory(
                    source_sha256=digest, hardware_key=hardware_key,
                    gpu_mib=math.ceil(predicted),
                )
            decision = bridge.decide(
                queued=queued, active=active, snapshot=snapshot,
                max_parallel=self.settings.gpu_scheduler.parallel_job_cap,
                hardware_key=hardware_key,
                packing_backend=self.settings.gpu_scheduler.packing_backend,
                backend_available=self.supervisor.available_backends(),
                trusted_reservations={},  # No generated-source calibration is verified yet.
                opaque_envelope_mib=opaque_envelope,
                prepared_memory_advisories=memory_advisories,
            )
            if (not decision.allowed and active and queued
                    and decision.reason in {"controller_capacity", "operator_envelope_exceeds_budget"}):
                # A count target can be physically unreachable even when
                # workers have valid training profiles. Inspect the same FIFO
                # head against the hard resource gate before lowering N.
                resource_probe = bridge.inspect_operator_resource_limit(
                    queued=queued, active=active, snapshot=snapshot,
                    max_parallel=self.settings.gpu_scheduler.parallel_job_cap,
                    hardware_key=hardware_key,
                    packing_backend=self.settings.gpu_scheduler.packing_backend,
                    backend_available=self.supervisor.available_backends(),
                    trusted_reservations={},
                    opaque_envelope_mib=opaque_envelope,
                    prepared_memory_advisories=memory_advisories,
                )
                if resource_probe.reason == "operator_envelope_exceeds_budget":
                    previous_alpha = bridge.controller.admission_limit
                    bridge.observe_operator_resource_hold(resource_probe)
                    if bridge.controller.admission_limit != previous_alpha:
                        self.event_logger.emit("v511_operator_resource_target_adjusted",
                                               job_id=resource_probe.job_id,
                                               payload={"alpha": bridge.controller.admission_limit,
                                                        "resource_probe": resource_probe.to_dict()})
                elif resource_probe.allowed and decision.reason == "controller_capacity":
                    previous_alpha = bridge.controller.admission_limit
                    if bridge.observe_operator_resource_recovery(resource_probe):
                        if bridge.controller.admission_limit != previous_alpha:
                            self.event_logger.emit("v511_operator_resource_target_recovered",
                                                   job_id=resource_probe.job_id,
                                                   payload={"alpha": bridge.controller.admission_limit,
                                                            "resource_probe": resource_probe.to_dict()})
                        decision = bridge.decide(
                            queued=queued, active=active, snapshot=snapshot,
                            max_parallel=self.settings.gpu_scheduler.parallel_job_cap,
                            hardware_key=hardware_key,
                            packing_backend=self.settings.gpu_scheduler.packing_backend,
                            backend_available=self.supervisor.available_backends(),
                            trusted_reservations={},
                            opaque_envelope_mib=opaque_envelope,
                            prepared_memory_advisories=memory_advisories,
                        )
        except (ValueError, TypeError, RuntimeError, OSError, KeyError) as exc:
            self._v511_blocked = True
            self.logger.error("v5.1.1 admission failed closed: %s", exc)
            self.event_logger.emit("v511_reconciliation_failed", payload={"error": str(exc)})
            return
        if not decision.allowed:
            if decision.reason != getattr(self, "_v511_last_hold", None):
                self.event_logger.emit("v511_admission_held", job_id=decision.job_id,
                                       payload=decision.to_dict())
            self._v511_last_hold = decision.reason
            return
        self._v511_last_hold = None
        plan = DispatchPlan(
            mode=decision.plan_mode, backend_name=decision.backend_name,
            job_ids=(decision.job_id,), reason="v5.1.1 " + decision.reason,
            objective_breakdown={"v511_admission": decision.to_dict(),
                                 "prepared_profile_count": len(profiles),
                                 "rate_adaptation": "verify_controller_events_before_attribution"},
            objective_version="adaptive_fifo_v511_production",
        )
        if not self._dispatch_plan(plan):
            return
        try:
            bridge.on_worker_launched(decision.job_id)
        except (ValueError, OSError) as exc:
            self._v511_blocked = True
            self.logger.error("v5.1.1 worker launched without durable controller receipt: %s", exc)
            self.event_logger.emit("v511_launch_receipt_failed", job_id=decision.job_id,
                                   payload={"error": str(exc)})
            return
        self.event_logger.emit("v511_worker_launched", job_id=decision.job_id,
                               payload=decision.to_dict())
