"""Durable v5.1.1 controller boundary for real generated-code jobs.

This module deliberately keeps profile evidence empty until a separate runtime
instrumentation contract proves exact successful optimizer updates and a stable
training graph. The controller can still enforce accepted FIFO order and its
hardware starting limit; it cannot claim learned rate decisions without proof.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import os
from pathlib import Path
import time

from ..domain import TrainingJob, parse_timestamp
from .adaptive_fifo_v511 import AdaptiveFIFO511Controller
from .fifo_experience import ExperienceStore
from .v511_production_admission import (
    AdmissionDecision, PreparedMemoryAdvisory, ResourceSnapshot,
    VerifiedReservation, decide_admission,
)


class V511ProductionBridge:
    """Own one campaign's controller state and verified admission inputs."""

    def __init__(self, *, campaign_id: str, state_dir: Path, gpu_name: str | None = None):
        if not campaign_id or "/" in campaign_id or ".." in campaign_id:
            raise ValueError("a single stable campaign identity is required")
        self.campaign_id = campaign_id
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.state_dir / "controller_state.json"
        self.store = ExperienceStore(campaign_id, path=self.state_dir / "experience")
        if self.state_path.exists():
            state = json.loads(self.state_path.read_text())
            self.controller = AdaptiveFIFO511Controller.restore_state(state, store=self.store)
            if self.controller.episode != campaign_id:
                raise ValueError("controller episode differs from campaign identity")
        else:
            if self.store.events:
                raise ValueError("controller state missing for nonempty experience history")
            self.controller = AdaptiveFIFO511Controller(
                "individual", store=self.store, episode=campaign_id, gpu_name=gpu_name,
            )
        self._last_queue: tuple[str, ...] = ()

    def _stamp(self, job: TrainingJob, hardware_key: str) -> TrainingJob:
        submitted = parse_timestamp(job.submitted_at)
        if submitted is None:
            raise ValueError("job has no durable submission time")
        accepted = submitted.timestamp() - self.controller.wall_offset
        if accepted > time.monotonic() + 0.01:
            raise ValueError("job submission timestamp is in the future")
        return job.copy(metadata={
            **job.metadata,
            "v51_accepted_at": accepted,
            "v51_hardware_key": hardware_key,
        })

    def _persist(self) -> None:
        self.store.checkpoint()
        payload = self.controller.export_state()
        temporary = self.state_path.with_suffix(".json.tmp")
        with temporary.open("w") as stream:
            json.dump(payload, stream, sort_keys=True, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(self.state_path)
        directory = os.open(self.state_dir, os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)

    def observe(
        self, *, queued: Sequence[TrainingJob], active: Sequence[TrainingJob],
        gpu_sample: Mapping[str, int | float], hardware_key: str,
        profiles: Mapping[str, dict] | None = None,
        completed_job_ids: Mapping[str, float] | None = None,
        terminal_job_ids: set[str],
    ) -> int:
        """Reconcile worker births before asking the controller for an alpha."""
        active_ids = {job.job_id for job in active}
        if not active_ids <= self.controller._launched.keys():
            raise ValueError("active worker lacks a durable v5.1.1 launch receipt")
        unresolved = self.controller._launched.keys() - active_ids - terminal_job_ids
        if unresolved:
            raise ValueError("launched worker lacks a verified active or terminal status")
        if not hardware_key or not isinstance(hardware_key, str):
            raise ValueError("verified hardware identity is required")
        if any(type(job.queue_sequence) is not int or job.queue_sequence <= 0
               for job in [*queued, *active]):
            raise ValueError("missing durable FIFO sequence")
        ordered = sorted(queued, key=lambda job: job.queue_sequence)
        all_jobs = [*ordered, *active]
        if (len({job.job_id for job in all_jobs}) != len(all_jobs)
                or len({job.queue_sequence for job in all_jobs}) != len(all_jobs)):
            raise ValueError("ambiguous durable FIFO identity")
        if any(job.job_id in self.controller._launched for job in ordered):
            raise ValueError("runnable queue still contains a launched worker")
        if active_ids & {job.job_id for job in ordered}:
            raise ValueError("worker appears in both runnable and active sets")
        stamped_queued = [self._stamp(job, hardware_key) for job in ordered]
        stamped_active = [self._stamp(job, hardware_key) for job in active]
        self.controller.observe(
            now=time.monotonic(), queued_jobs=stamped_queued,
            running_jobs=stamped_active, profiles=dict(profiles or {}),
            gpu_sample=dict(gpu_sample), completed_job_ids=dict(completed_job_ids or {}),
        )
        self._last_queue = tuple(job.job_id for job in ordered)
        self._persist()
        return self.controller.admission_limit

    def decide(
        self, *, queued: Sequence[TrainingJob], active: Sequence[TrainingJob],
        snapshot: ResourceSnapshot, max_parallel: int, hardware_key: str,
        packing_backend: str, backend_available: dict[str, bool],
        trusted_reservations: Mapping[str, VerifiedReservation],
        opaque_envelope_mib: tuple[int, int] | None = None,
        prepared_memory_advisories: Mapping[str, PreparedMemoryAdvisory] | None = None,
    ) -> AdmissionDecision:
        ordered = tuple(job.job_id for job in sorted(queued, key=lambda job: job.queue_sequence))
        if ordered != self._last_queue:
            raise ValueError("queue changed since v5.1.1 controller observation")
        return decide_admission(
            queued=list(queued), active=list(active), snapshot=snapshot,
            controller_alpha=self.controller.admission_limit,
            max_parallel=max_parallel, hardware_key=hardware_key,
            packing_backend=packing_backend, backend_available=backend_available,
            trusted_reservations=trusted_reservations,
            opaque_envelope_mib=opaque_envelope_mib,
            prepared_memory_advisories=prepared_memory_advisories,
        )

    def inspect_operator_resource_limit(
        self, *, queued: Sequence[TrainingJob], active: Sequence[TrainingJob],
        snapshot: ResourceSnapshot, max_parallel: int, hardware_key: str,
        packing_backend: str, backend_available: dict[str, bool],
        trusted_reservations: Mapping[str, VerifiedReservation],
        opaque_envelope_mib: tuple[int, int] | None = None,
        prepared_memory_advisories: Mapping[str, PreparedMemoryAdvisory] | None = None,
    ) -> AdmissionDecision:
        """Read-only check of the FIFO head beyond the current count target."""
        ordered = tuple(job.job_id for job in sorted(queued, key=lambda job: job.queue_sequence))
        if ordered != self._last_queue:
            raise ValueError("queue changed since v5.1.1 controller observation")
        return decide_admission(
            queued=list(queued), active=list(active), snapshot=snapshot,
            controller_alpha=self.controller.max_alpha,
            max_parallel=max_parallel, hardware_key=hardware_key,
            packing_backend=packing_backend, backend_available=backend_available,
            trusted_reservations=trusted_reservations,
            opaque_envelope_mib=opaque_envelope_mib,
            prepared_memory_advisories=prepared_memory_advisories,
        )

    def observe_operator_resource_hold(self, decision: AdmissionDecision) -> bool:
        if (not isinstance(decision, AdmissionDecision)
                or decision.job_id != (self._last_queue[0] if self._last_queue else None)
                or decision.controller_alpha != self.controller.max_alpha):
            raise ValueError("resource probe does not match current FIFO head")
        changed = self.controller.observe_operator_resource_hold(
            now=time.monotonic(), head_id=decision.job_id,
            resident_count=decision.resident_count, evidence=decision.to_dict())
        if changed:
            self._persist()
        return changed

    def observe_operator_resource_recovery(self, decision: AdmissionDecision) -> bool:
        if (not isinstance(decision, AdmissionDecision)
                or decision.job_id != (self._last_queue[0] if self._last_queue else None)
                or decision.controller_alpha != self.controller.max_alpha):
            raise ValueError("resource probe does not match current FIFO head")
        changed = self.controller.observe_operator_resource_recovery(
            now=time.monotonic(), head_id=decision.job_id,
            resident_count=decision.resident_count, evidence=decision.to_dict())
        if changed:
            self._persist()
        return changed

    def on_worker_launched(self, job_id: str) -> None:
        """Persist one successful worker birth; an uncertain crash holds restart."""
        if not self._last_queue or self._last_queue[0] != job_id:
            raise ValueError("worker birth is not the accepted FIFO head")
        self.controller.on_launch(job_id, time.monotonic())
        self._last_queue = self._last_queue[1:]
        self._persist()
