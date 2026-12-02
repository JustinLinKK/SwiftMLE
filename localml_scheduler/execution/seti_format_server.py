"""Loopback SETI submission-format checker using public IDs only; not a grader."""

import csv
from email import policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
import os
from pathlib import Path
import re


COMPETITION_ID = "seti-breakthrough-listen"
MAX_BODY_BYTES = 4 * 1024 * 1024
COLUMNS = ["id", "target"]
DECIMAL = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\Z")


def _rows(contents: bytes) -> list[dict[str, str]]:
    reader = csv.DictReader(io.StringIO(contents.decode("utf-8-sig"), newline=""))
    if reader.fieldnames != COLUMNS:
        raise ValueError("Expected exactly id,target columns")
    rows = list(reader)
    if not rows or any(None in row or any(value is None for value in row.values()) for row in rows):
        raise ValueError("Missing or extra submission fields")
    return rows


def validate_submission(contents: bytes, sample_submission: Path) -> tuple[bool, str]:
    try:
        expected = _rows(sample_submission.read_bytes())
        expected_ids = [row["id"] for row in expected]
        if len(expected_ids) != len(set(expected_ids)) or any(not item.strip() for item in expected_ids):
            return False, "Invalid public sample-submission IDs"
        rows = _rows(contents)
        if [row["id"] for row in rows] != expected_ids:
            return False, "Submission IDs or row order do not match the public sample"
        if any(not DECIMAL.fullmatch(row["target"].strip()) for row in rows):
            return False, "Targets must be decimal probabilities from 0 to 1"
        probabilities = [float(row["target"]) for row in rows]
        if any(not math.isfinite(value) or value < 0 or value > 1 for value in probabilities):
            return False, "Targets must be finite probabilities from 0 to 1"
    except (OSError, UnicodeDecodeError, ValueError, csv.Error, TypeError):
        return False, "Submission or public sample is unreadable or invalid"
    return True, "Public SETI submission format is valid"


def create_server(host: str, port: int, sample_submission: Path) -> ThreadingHTTPServer:
    if host != "127.0.0.1":
        raise ValueError("Format checker must bind to loopback")
    valid, reason = validate_submission(sample_submission.read_bytes(), sample_submission)
    if not valid:
        raise ValueError(f"Invalid SETI public sample: {reason}")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, _format: str, *_args: object) -> None:
            return

        def _send(self, status: int, payload: dict[str, object]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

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
            parts = [
                part for part in message.iter_parts()
                if part.get_param("name", header="content-disposition") == "file"
            ]
            if len(parts) != 1:
                self._send(400, {"error": "exactly one file is required"})
                return
            valid, reason = validate_submission(parts[0].get_payload(decode=True), sample_submission)
            self._send(200, {"is_valid": valid, "result": reason})

    return ThreadingHTTPServer((host, port), Handler)


def main() -> None:
    sample = Path(os.environ["SETI_SAMPLE_SUBMISSION"])
    port = int(os.environ.get("SETI_FORMAT_PORT", "5001"))
    create_server("127.0.0.1", port, sample).serve_forever(poll_interval=0.5)


if __name__ == "__main__":
    main()
