"""Conservative same-graph completion-phase proxy from completed candidates."""

from __future__ import annotations

from datetime import datetime
import math


PHASES = ("startup", "finish", "delivery")
OBSERVATION_SCHEMA = "v511_completion_phase_observation_v1"
FINGERPRINT_SCHEMA = "fifo_training_fingerprint_v1"


def _timestamp(value: str) -> float:
    if not isinstance(value, str):
        raise ValueError("phase observation has no timestamp")
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        raise ValueError("phase observation has no timezone")
    return parsed.timestamp()


def bind_phase_observation(sample: dict, profile: dict, *, backend: str) -> dict:
    """Bind one source-verified timing sample to its captured graph profile."""
    fp = profile.get("v511_fingerprint") if isinstance(profile, dict) else None
    if (not isinstance(sample, dict) or sample.get("schema") != OBSERVATION_SCHEMA
            or sample.get("role") != "completed_same_source_observation"
            or not isinstance(fp, dict) or fp.get("schema") != FINGERPRINT_SCHEMA
            or not fp.get("exact") or not backend
            or type(profile.get("batch_size")) is not int
            or profile["batch_size"] <= 0):
        raise ValueError("phase sample or profile is incomplete")
    files = fp.get("source_provenance", {}).get("files", [])
    if not any(isinstance(row, dict) and row.get("sha256") == sample.get("source_sha256")
               for row in files):
        raise ValueError("profile graph is not bound to the measured source")
    for name in PHASES:
        value = sample.get(name + "_seconds")
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value < 0):
            raise ValueError("invalid measured completion phase")
    _timestamp(sample.get("observed_at"))
    return {**sample, "fingerprint_exact": fp["exact"],
            "batch_size": profile["batch_size"], "backend": backend}


def phase_model_from_completed(
    *, target_job_signature: str, target_source_sha256: str,
    target_profile: dict, hardware_key: str, backend: str,
    completed: list[dict], now: datetime, ttl_seconds: float = 3600,
) -> dict | None:
    """Transfer only a stable three-source same-graph envelope to a new job.

    This is a measured proxy, not a proof of the new source's future latency.
    A missing or variable cohort leaves the scheduler without a phase model.
    """
    if (not target_job_signature or not target_source_sha256 or not hardware_key
            or not backend or not isinstance(now, datetime) or now.tzinfo is None
            or isinstance(ttl_seconds, bool) or not isinstance(ttl_seconds, (int, float))
            or not math.isfinite(ttl_seconds) or ttl_seconds <= 0):
        raise ValueError("invalid phase target or freshness window")
    fp = target_profile.get("v511_fingerprint") if isinstance(target_profile, dict) else None
    if (not isinstance(fp, dict) or fp.get("schema") != FINGERPRINT_SCHEMA
            or not fp.get("exact") or type(target_profile.get("batch_size")) is not int):
        return None
    files = fp.get("source_provenance", {}).get("files", [])
    if not any(isinstance(row, dict) and row.get("sha256") == target_source_sha256
               for row in files):
        return None
    accepted = []
    source_ids = set()
    job_ids = set()
    for row in completed:
        if not isinstance(row, dict):
            raise ValueError("invalid completed phase calibration")
        if (row.get("schema") != OBSERVATION_SCHEMA
                or row.get("role") != "completed_same_source_observation"
                or row.get("hardware_key") != hardware_key
                or row.get("fingerprint_exact") != fp["exact"]
                or row.get("batch_size") != target_profile["batch_size"]
                or row.get("backend") != backend
                or row.get("source_sha256") == target_source_sha256):
            continue
        observed = _timestamp(row.get("observed_at"))
        if not 0 <= now.timestamp() - observed <= ttl_seconds:
            continue
        source_id, job_id = row.get("source_sha256"), row.get("job_id")
        if (not source_id or not job_id or source_id in source_ids or job_id in job_ids):
            raise ValueError("phase calibration has duplicate source or job")
        for name in PHASES:
            value = row.get(name + "_seconds")
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value < 0):
                raise ValueError("invalid completed phase calibration")
        source_ids.add(source_id)
        job_ids.add(job_id)
        accepted.append(row)
    if len(accepted) < 3:
        return None
    # Each independent candidate must fit an envelope estimated from the
    # other candidates. A wildly variable finalization path cannot transfer.
    for index, row in enumerate(accepted):
        others = accepted[:index] + accepted[index + 1:]
        if any(row[name + "_seconds"] > 1.5 * max(other[name + "_seconds"] for other in others) + .25
               for name in PHASES):
            return None
    bounds = {name: 1.5 * max(row[name + "_seconds"] for row in accepted) + .25
              for name in PHASES}
    latest = max(accepted, key=lambda row: _timestamp(row["observed_at"]))
    return {
        "source": "measured_phase_model_v1",
        "covers_required_phases": True,
        "job_signature": target_job_signature,
        "hardware_key": hardware_key,
        "backend": backend,
        "batch_size": target_profile["batch_size"],
        "observed_at": latest["observed_at"],
        **{name + "_seconds": bounds[name] for name in PHASES},
        "pause_seconds": 0.0,
        "resume_seconds": 0.0,
        "model_role": "three_source_same_graph_empirical_envelope_proxy",
        "calibration_job_ids": sorted(job_ids),
        "calibration_source_sha256": sorted(source_ids),
        "transfer_note": "same captured graph and recipe; finalization and delivery remain cross-source estimates",
    }
