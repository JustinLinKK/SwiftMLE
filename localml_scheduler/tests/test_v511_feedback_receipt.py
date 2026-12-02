"""Controller feedback timing must preserve identity and clock order."""

from hashlib import sha256
import json
import time

import pytest

from localml_scheduler.adapters.v511_feedback_receipt import (
    feedback_receipt_path,
    read_feedback_receipt,
    write_feedback_receipt,
)


def test_feedback_receipt_binds_source_job_and_monotonic_terminal(tmp_path):
    source = tmp_path / "runfile.py"
    source.write_text("print('candidate')\n")
    digest = sha256(source.read_bytes()).hexdigest()
    path = feedback_receipt_path(tmp_path / "result.json", "candidate_1")
    terminal = time.monotonic_ns()
    receipt = write_feedback_receipt(
        path, job_id="job-1", source_path=source, status="COMPLETED",
        finished_at="2026-11-21T00:00:00+00:00", terminal_monotonic_ns=terminal,
    )
    assert receipt["terminal_monotonic_ns"] == terminal
    assert receipt["feedback_monotonic_ns"] >= terminal
    assert read_feedback_receipt(path, job_id="job-1", source_sha256=digest) == receipt
    with pytest.raises(ValueError, match="identity"):
        read_feedback_receipt(path, job_id="other", source_sha256=digest)
    with pytest.raises(FileExistsError):
        write_feedback_receipt(
            path, job_id="job-1", source_path=source, status="COMPLETED",
            finished_at="2026-11-21T00:00:00+00:00", terminal_monotonic_ns=terminal,
        )


def test_feedback_receipt_rejects_future_or_reversed_clock(tmp_path):
    source = tmp_path / "runfile.py"
    source.write_text("print('candidate')\n")
    digest = sha256(source.read_bytes()).hexdigest()
    path = feedback_receipt_path(tmp_path / "result.json", "candidate_1")
    with pytest.raises(ValueError, match="clock"):
        write_feedback_receipt(
            path, job_id="job-1", source_path=source, status="FAILED",
            finished_at="2026-11-21T00:00:00+00:00",
            terminal_monotonic_ns=time.monotonic_ns() + 10_000_000_000,
        )
    assert not path.exists()
    write_feedback_receipt(
        path, job_id="job-1", source_path=source, status="FAILED",
        finished_at="2026-11-21T00:00:00+00:00",
        terminal_monotonic_ns=time.monotonic_ns(),
    )
    payload = json.loads(path.read_text())
    payload["terminal_monotonic_ns"] = payload["feedback_monotonic_ns"] + 1
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="identity"):
        read_feedback_receipt(path, job_id="job-1", source_sha256=digest)
