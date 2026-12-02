"""Fail-closed resource admission for generated-code v5.1.1 agent jobs.

The controller owns the first-in-first-out count target. This gate only
decides whether the next accepted source can safely occupy another slot.
Opaque generated code runs solo unless the operator explicitly supplies a
bounded, source-agnostic envelope for the isolated candidate workers.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
import math
import re
import time
from collections.abc import Mapping

from ..domain import TrainingJob


@dataclass(frozen=True, slots=True)
class ResourceSnapshot:
    gpu_used_mib: int
    gpu_total_mib: int
    host_used_mib: int
    host_total_mib: int
    sampled_at_monotonic: float

    def __post_init__(self) -> None:
        for name in ("gpu_used_mib", "gpu_total_mib", "host_used_mib", "host_total_mib"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"invalid resource sample: {name}")
        if (self.gpu_total_mib <= 0 or self.host_total_mib <= 0
                or self.gpu_used_mib > self.gpu_total_mib
                or self.host_used_mib > self.host_total_mib):
            raise ValueError("invalid resource capacity")
        if not math.isfinite(self.sampled_at_monotonic):
            raise ValueError("invalid resource sample timestamp")


@dataclass(frozen=True, slots=True)
class AdmissionDecision:
    allowed: bool
    reason: str
    job_id: str | None
    backend_name: str | None
    plan_mode: str | None
    controller_alpha: int
    effective_cap: int
    resident_count: int
    gpu_budget_mib: int
    host_budget_mib: int
    gpu_reservation_mib: int | None = None
    host_reservation_mib: int | None = None
    reservation_source: str | None = None
    gpu_memory_advisory_mib: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class VerifiedReservation:
    """Scheduler-owned calibration result, never populated from candidate metadata."""

    source_sha256: str
    hardware_key: str
    gpu_mib: int
    host_mib: int


@dataclass(frozen=True, slots=True)
class PreparedMemoryAdvisory:
    """Source-bound predictor output; it may veto packing, never justify it."""

    source_sha256: str
    hardware_key: str
    gpu_mib: int


def _source_bound_reservation(
    job: TrainingJob, hardware_key: str,
    trusted_reservations: Mapping[str, VerifiedReservation],
) -> tuple[int, int] | None:
    receipt = trusted_reservations.get(job.job_id)
    if receipt is None:
        return None
    if not isinstance(receipt, VerifiedReservation):
        raise ValueError("invalid scheduler-owned reservation receipt")
    source_digest = receipt.source_sha256
    hardware = receipt.hardware_key
    gpu = receipt.gpu_mib
    host = receipt.host_mib
    if (not isinstance(source_digest, str)
            or re.fullmatch(r"[0-9a-f]{64}", source_digest) is None
            or hardware != hardware_key
            or type(gpu) is not int or gpu <= 0
            or type(host) is not int or host <= 0):
        raise ValueError("invalid v5.1.1 source-bound reservation receipt")
    source = Path(job.baseline_model_path)
    if not source.is_file() or sha256(source.read_bytes()).hexdigest() != source_digest:
        raise ValueError("candidate source differs from its v5.1.1 reservation")
    return gpu, host


def _source_bound_advisory(
    job: TrainingJob, hardware_key: str,
    advisories: Mapping[str, PreparedMemoryAdvisory],
) -> int | None:
    advisory = advisories.get(job.job_id)
    if advisory is None:
        return None
    if (not isinstance(advisory, PreparedMemoryAdvisory)
            or re.fullmatch(r"[0-9a-f]{64}", advisory.source_sha256) is None
            or advisory.hardware_key != hardware_key
            or type(advisory.gpu_mib) is not int or advisory.gpu_mib <= 0):
        raise ValueError("invalid source-bound predictor memory advisory")
    source = Path(job.baseline_model_path)
    if not source.is_file() or source.is_symlink() or sha256(source.read_bytes()).hexdigest() != advisory.source_sha256:
        raise ValueError("candidate source differs from its predictor memory advisory")
    return advisory.gpu_mib


def decide_admission(
    *, queued: list[TrainingJob], active: list[TrainingJob], snapshot: ResourceSnapshot,
    controller_alpha: int, max_parallel: int, hardware_key: str,
    packing_backend: str, backend_available: dict[str, bool],
    trusted_reservations: Mapping[str, VerifiedReservation],
    opaque_envelope_mib: tuple[int, int] | None = None,
    prepared_memory_advisories: Mapping[str, PreparedMemoryAdvisory] | None = None,
) -> AdmissionDecision:
    """Inspect the next queued source without skipping it or starting a worker."""
    if (type(controller_alpha) is not int or controller_alpha < 1
            or type(max_parallel) is not int or max_parallel < 1):
        raise ValueError("invalid controller or campaign width")
    if opaque_envelope_mib is not None:
        if (not isinstance(opaque_envelope_mib, tuple)
                or len(opaque_envelope_mib) != 2
                or any(type(value) is not int or value <= 0
                       for value in opaque_envelope_mib)):
            raise ValueError("invalid operator opaque resource envelope")
    sample_age = time.monotonic() - snapshot.sampled_at_monotonic
    if sample_age < 0 or sample_age > 2:
        raise ValueError("resource snapshot is stale or from the future")
    cap = min(controller_alpha, max_parallel)
    gpu_budget = math.floor(snapshot.gpu_total_mib * .9)
    host_budget = math.floor(snapshot.host_total_mib * .85)
    if (len({job.job_id for job in queued + active}) != len(queued) + len(active)
            or any(type(job.queue_sequence) is not int or job.queue_sequence <= 0
                   for job in queued + active)):
        raise ValueError("candidate queue identity is not proven")
    ordered = sorted(queued, key=lambda job: (job.queue_sequence, job.job_id))
    if len({job.queue_sequence for job in queued + active}) != len(queued) + len(active):
        raise ValueError("ambiguous first-in-first-out acceptance order")
    head = ordered[0] if ordered else None
    advisories = prepared_memory_advisories or {}
    head_advisory = (_source_bound_advisory(head, hardware_key, advisories)
                     if head is not None else None)
    common = dict(job_id=head.job_id if head else None, controller_alpha=controller_alpha,
                  effective_cap=cap, resident_count=len(active),
                  gpu_budget_mib=gpu_budget, host_budget_mib=host_budget,
                  gpu_memory_advisory_mib=head_advisory)

    def hold(reason: str) -> AdmissionDecision:
        return AdmissionDecision(False, reason, backend_name=None, plan_mode=None, **common)

    if head is None:
        return hold("queue_empty")
    if len(active) >= cap:
        return hold("controller_capacity")
    if not backend_available.get("exclusive", False):
        return hold("no_execution_backend")
    if not head.packing.eligible:
        if active:
            return hold("packing_ineligible_requires_solo")
        if (snapshot.gpu_used_mib > gpu_budget * .1
                or snapshot.host_used_mib > host_budget * .5):
            return hold("packing_ineligible_requires_idle_resources")
        return AdmissionDecision(True, "packing_ineligible_solo", backend_name="exclusive",
                                 plan_mode="exclusive", reservation_source="not_pack_eligible",
                                 **common)

    source_bound_head = _source_bound_reservation(head, hardware_key, trusted_reservations)
    if (source_bound_head is None and opaque_envelope_mib is not None
            and head_advisory is not None and head_advisory > opaque_envelope_mib[0]):
        if active:
            return hold("predicted_memory_exceeds_operator_envelope")
        if (head_advisory > gpu_budget
                or snapshot.gpu_used_mib > gpu_budget * .1
                or snapshot.host_used_mib > host_budget * .5):
            return hold("predicted_memory_requires_idle_resources")
        return AdmissionDecision(True, "predicted_memory_requires_solo",
                                 backend_name="exclusive", plan_mode="exclusive",
                                 reservation_source="predictor_advisory_veto", **common)
    candidate_reservation = source_bound_head
    if source_bound_head is None:
        if opaque_envelope_mib is None:
            if active:
                return hold("opaque_candidate_requires_solo")
            if (snapshot.gpu_used_mib > gpu_budget * .1
                    or snapshot.host_used_mib > host_budget * .5):
                return hold("opaque_candidate_requires_idle_resources")
            return AdmissionDecision(True, "opaque_solo", backend_name="exclusive",
                                     plan_mode="exclusive", reservation_source="unverified_opaque",
                                     **common)
        candidate_reservation = opaque_envelope_mib

    source_bound_active = [
        _source_bound_reservation(job, hardware_key, trusted_reservations)
        for job in active
    ]
    if (opaque_envelope_mib is not None
            and any(receipt is None and (prediction := _source_bound_advisory(job, hardware_key, advisories)) is not None
                    and prediction > opaque_envelope_mib[0]
                    for job, receipt in zip(active, source_bound_active))):
        return hold("predicted_resident_memory_prevents_packing")
    active_reservations = [
        receipt or opaque_envelope_mib for receipt in source_bound_active
    ]
    if any(value is None for value in active_reservations):
        return hold("opaque_resident_prevents_packing")
    gpu_reserve, host_reserve = candidate_reservation
    gpu_occupied = sum(value[0] for value in active_reservations if value is not None)
    host_occupied = sum(value[1] for value in active_reservations if value is not None)
    opaque = source_bound_head is None or any(value is None for value in source_bound_active)
    if opaque:
        # The fallback is an operator risk bound, not a measured source peak.
        # Count live usage and every outstanding envelope conservatively.
        exceeds = (snapshot.gpu_used_mib + gpu_occupied + gpu_reserve > gpu_budget
                   or snapshot.host_used_mib + host_occupied + host_reserve > host_budget)
    else:
        exceeds = (max(gpu_occupied, snapshot.gpu_used_mib) + gpu_reserve > gpu_budget
                   or max(host_occupied, snapshot.host_used_mib) + host_reserve > host_budget)
    if exceeds:
        return hold("operator_envelope_exceeds_budget" if opaque else
                    "source_bound_reservation_exceeds_budget")
    if active:
        if (not backend_available.get(packing_backend, False)
                or any(job.metadata.get("placement_backend") != packing_backend for job in active)
                or not head.packing.allows_backend(packing_backend)):
            return hold("compatible_packing_backend_unavailable")
        backend_name, plan_mode = packing_backend, "concurrent_group"
    elif backend_available.get(packing_backend, False) and head.packing.allows_backend(packing_backend):
        backend_name, plan_mode = packing_backend, "stack_anchor"
    else:
        backend_name, plan_mode = "exclusive", "exclusive"
    return AdmissionDecision(True, "operator_bounded_fit" if opaque else "source_bound_fit",
                             backend_name=backend_name,
                             plan_mode=plan_mode, gpu_reservation_mib=gpu_reserve,
                             host_reservation_mib=host_reserve,
                             reservation_source=("operator_opaque_envelope" if opaque else
                                                 "same_source_same_hardware_receipt"), **common)
