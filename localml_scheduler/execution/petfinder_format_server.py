"""Loopback submission-format check for the Petfinder task.

This checks the public sample-submission contract only. It does not grade
predictions or replace the competition's private metric evaluation.
"""

from __future__ import annotations

import csv
from email import policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
import os
from pathlib import Path


COMPETITION_ID = "petfinder-pawpularity-score"
MAX_BODY_BYTES = 4 * 1024 * 1024


def _ids(path: Path) -> list[str]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["Id", "Pawpularity"]:
            raise ValueError("sample submission must have Id,Pawpularity columns")
        ids = [row["Id"] for row in reader]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("sample submission has missing or duplicate IDs")
    return ids


def validate_submission(contents: bytes, expected_ids: list[str]) -> tuple[bool, str]:
    try:
        text = contents.decode("utf-8-sig")
        reader = csv.DictReader(io.StringIO(text, newline=""))
        if reader.fieldnames != ["Id", "Pawpularity"]:
            return False, "Expected exactly Id,Pawpularity columns"
        rows = list(reader)
        if [row.get("Id") for row in rows] != expected_ids:
            return False, "Submission IDs or row order do not match sample_submission.csv"
        if any(None in row or not math.isfinite(float(row["Pawpularity"])) for row in rows):
            return False, "Predictions must be finite numbers"
    except (UnicodeDecodeError, ValueError, TypeError, KeyError):
        return False, "Submission is not a valid numeric CSV"
    return True, "Public Petfinder submission format is valid"


def create_server(host: str, port: int, sample_submission: Path) -> ThreadingHTTPServer:
    if host != "127.0.0.1":
        raise ValueError("Format checker must bind to loopback")
    expected_ids = _ids(sample_submission)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, _format: str, *_args: object) -> None:
            return

        def _send(self, status: int, payload: dict[str, object]) -> None:
            data = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send(200, {"status": "running"})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path != "/validate":
                self._send(404, {"error": "not found"})
                return
            if self.headers.get("exp-id") != COMPETITION_ID:
                self._send(400, {"error": "wrong competition"})
                return
            try:
                size = int(self.headers.get("Content-Length", ""))
            except ValueError:
                self._send(411, {"error": "content length required"})
                return
            if not 0 < size <= MAX_BODY_BYTES:
                self._send(413, {"error": "invalid request size"})
                return
            content_type = self.headers.get("Content-Type", "")
            if not content_type.startswith("multipart/form-data;"):
                self._send(400, {"error": "multipart file required"})
                return
            header = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode()
            message = BytesParser(policy=policy.default).parsebytes(header + self.rfile.read(size))
            file_parts = [
                part for part in message.iter_parts()
                if part.get_param("name", header="content-disposition") == "file"
            ]
            if len(file_parts) != 1:
                self._send(400, {"error": "exactly one file is required"})
                return
            valid, result = validate_submission(file_parts[0].get_payload(decode=True), expected_ids)
            self._send(200, {"is_valid": valid, "result": result})

    return ThreadingHTTPServer((host, port), Handler)


def main() -> None:
    sample = Path(os.environ["PETFINDER_SAMPLE_SUBMISSION"])
    create_server("127.0.0.1", 5001, sample).serve_forever(poll_interval=0.5)


if __name__ == "__main__":
    main()
