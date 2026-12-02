"""Validate public Detecting Insults submissions without accessing private labels."""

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
import re


COMPETITION_ID = "detecting-insults-in-social-commentary"
HEADER = ("Insult", "Date", "Comment")
MAX_BODY_BYTES = 16 * 1024 * 1024
DECIMAL = re.compile(r"[+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\Z")


def _rows(contents: bytes) -> list[list[str]]:
    return list(csv.reader(io.StringIO(contents.decode("utf-8-sig"), newline=""), strict=True))


def validate_submission(contents: bytes, sample_submission: Path) -> tuple[bool, str]:
    try:
        expected = _rows(sample_submission.read_bytes())
        actual = _rows(contents)
        if (len(expected) < 2 or tuple(expected[0]) != HEADER or
                any(len(row) != 3 or row[0].strip() not in {"0", "0.0"}
                    for row in expected[1:])):
            return False, "Public sample has invalid columns or contains nonzero labels"
        if not actual or tuple(actual[0]) != HEADER:
            return False, "Submission columns do not match the public sample"
        if (len(actual) != len(expected) or
                any(len(row) != 3 for row in actual[1:]) or
                [row[1:] for row in actual[1:]] != [row[1:] for row in expected[1:]]):
            return False, "Submission dates, comments, row order, or row count do not match"
        for row in actual[1:]:
            value = row[0].strip()
            if not DECIMAL.fullmatch(value):
                return False, "Insult predictions must be decimal probabilities"
            probability = float(value)
            if not math.isfinite(probability) or not 0 <= probability <= 1:
                return False, "Insult predictions must be finite probabilities from 0 to 1"
    except (OSError, UnicodeDecodeError, csv.Error, TypeError, ValueError):
        return False, "Submission or public sample is unreadable or invalid"
    return True, "Public Detecting Insults submission format is valid"


def create_server(host: str, port: int, sample_submission: Path) -> ThreadingHTTPServer:
    if host != "127.0.0.1":
        raise ValueError("Format checker must bind to loopback")
    valid, reason = validate_submission(sample_submission.read_bytes(), sample_submission)
    if not valid:
        raise ValueError(f"Invalid Detecting Insults public sample: {reason}")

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
    sample = Path(os.environ["INSULTS_SAMPLE_SUBMISSION"])
    port = int(os.environ.get("INSULTS_FORMAT_PORT", "5001"))
    create_server("127.0.0.1", port, sample).serve_forever(poll_interval=0.5)


if __name__ == "__main__":
    main()
