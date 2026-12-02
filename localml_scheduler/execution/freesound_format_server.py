"""Public Freesound submission-format checker; this is not a scorer."""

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


COMPETITION_ID = "freesound-audio-tagging-2019"
MAX_BODY_BYTES = 16 * 1024 * 1024
DECIMAL = re.compile(r"[+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\Z")


def _rows(contents: bytes) -> list[list[str]]:
    return list(csv.reader(io.StringIO(contents.decode("utf-8-sig"), newline=""), strict=True))


def validate_submission(contents: bytes, sample_submission: Path) -> tuple[bool, str]:
    try:
        expected = _rows(sample_submission.read_bytes())
        actual = _rows(contents)
    except (OSError, UnicodeDecodeError, csv.Error, TypeError):
        return False, "Submission or public sample is unreadable"
    if not expected or not actual:
        return False, "Submission or public sample is empty"
    labels = expected[0][1:]
    if (expected[0][0] != "fname" or not labels or
            any(not label.strip() for label in labels) or len(labels) != len(set(labels))):
        return False, "Invalid public sample columns"
    expected_ids = [row[0] for row in expected[1:] if row]
    if (not expected_ids or len(expected_ids) != len(expected) - 1 or
            len(expected_ids) != len(set(expected_ids)) or
            any(not item.strip() or len(row) != len(expected[0]) for item, row in zip(expected_ids, expected[1:]))):
        return False, "Invalid public sample rows"
    if expected[0] != actual[0]:
        return False, "Submission columns do not match the public sample"
    if [row[0] for row in expected[1:]] != [row[0] for row in actual[1:]]:
        return False, "Submission filenames or row order do not match the public sample"
    if any(len(row) != len(expected[0]) for row in actual[1:]):
        return False, "Prediction column count does not match the header"
    for row in actual[1:]:
        for raw in row[1:]:
            value = raw.strip()
            if not DECIMAL.fullmatch(value):
                return False, "Predictions must be decimal probabilities"
            probability = float(value)
            if not math.isfinite(probability) or not 0 <= probability <= 1:
                return False, "Predictions must be finite probabilities from 0 to 1"
    return True, "Public Freesound submission format is valid"


def create_server(host: str, port: int, sample_submission: Path) -> ThreadingHTTPServer:
    if host != "127.0.0.1":
        raise ValueError("Format checker must bind to loopback")
    valid, reason = validate_submission(sample_submission.read_bytes(), sample_submission)
    if not valid:
        raise ValueError(f"Invalid Freesound public sample: {reason}")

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
            try:
                message = BytesParser(policy=policy.default).parsebytes(header + self.rfile.read(size))
                parts = [
                    part for part in message.iter_parts()
                    if part.get_param("name", header="content-disposition") == "file"
                ]
            except (TypeError, ValueError, AttributeError):
                self._send(400, {"error": "invalid multipart request"})
                return
            if len(parts) != 1:
                self._send(400, {"error": "exactly one file is required"})
                return
            valid, reason = validate_submission(parts[0].get_payload(decode=True), sample_submission)
            self._send(200, {"is_valid": valid, "result": reason})

    return ThreadingHTTPServer((host, port), Handler)


def main() -> None:
    sample = Path(os.environ["FREESOUND_SAMPLE_SUBMISSION"])
    port = int(os.environ.get("FREESOUND_FORMAT_PORT", "5001"))
    create_server("127.0.0.1", port, sample).serve_forever(poll_interval=0.5)


if __name__ == "__main__":
    main()
