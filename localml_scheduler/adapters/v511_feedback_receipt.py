"""Controller-owned receipt for the time a terminal candidate reaches MLEvolve."""

from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
import re
import time


SCHEMA = "v511_mlevolve_feedback_delivery_v1"


def feedback_receipt_path(result_path: Path, node_id: str) -> Path:
    if re.fullmatch(r"[A-Za-z0-9_-]+", node_id) is None:
        raise ValueError("invalid feedback node identity")
    return Path(result_path).parent / f"v511_feedback_{node_id}.json"


def write_feedback_receipt(
    path: Path, *, job_id: str, source_path: Path, status: str,
    finished_at: str, terminal_monotonic_ns: int,
) -> dict:
    """Write once after the controller has read the terminal worker result."""
    if (not job_id or not isinstance(job_id, str)
            or status not in {"COMPLETED", "FAILED", "CANCELLED"}
            or not isinstance(finished_at, str) or not finished_at
            or type(terminal_monotonic_ns) is not int or terminal_monotonic_ns <= 0):
        raise ValueError("terminal feedback identity is incomplete")
    source = Path(source_path)
    if not source.is_file() or source.is_symlink():
        raise ValueError("feedback source is missing or linked")
    feedback_ns = time.monotonic_ns()
    if terminal_monotonic_ns > feedback_ns:
        raise ValueError("terminal clock is later than controller feedback")
    payload = {
        "schema": SCHEMA,
        "job_id": job_id,
        "source_sha256": sha256(source.read_bytes()).hexdigest(),
        "terminal_status": status,
        "finished_at": finished_at,
        "terminal_monotonic_ns": terminal_monotonic_ns,
        "feedback_monotonic_ns": feedback_ns,
    }
    destination = Path(path)
    if not destination.parent.is_dir() or destination.parent.is_symlink():
        raise ValueError("feedback directory is not a real directory")
    data = (json.dumps(payload, sort_keys=True, allow_nan=False) + "\n").encode()
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    fd = os.open(destination, flags, 0o600)
    try:
        if os.write(fd, data) != len(data):
            raise OSError("partial feedback receipt")
        os.fsync(fd)
    finally:
        os.close(fd)
    return payload


def read_feedback_receipt(
    path: Path, *, job_id: str, source_sha256: str,
) -> dict:
    destination = Path(path)
    if not destination.is_file() or destination.is_symlink():
        raise ValueError("feedback receipt is missing or linked")
    payload = json.loads(destination.read_text())
    if (not isinstance(payload, dict) or payload.get("schema") != SCHEMA
            or payload.get("job_id") != job_id
            or payload.get("source_sha256") != source_sha256
            or payload.get("terminal_status") not in {"COMPLETED", "FAILED", "CANCELLED"}
            or type(payload.get("feedback_monotonic_ns")) is not int
            or payload["feedback_monotonic_ns"] <= 0
            or type(payload.get("terminal_monotonic_ns")) is not int
            or not 0 < payload["terminal_monotonic_ns"] <= payload["feedback_monotonic_ns"]
            or not isinstance(payload.get("finished_at"), str)
            or not payload["finished_at"]):
        raise ValueError("feedback receipt identity is invalid")
    return payload
