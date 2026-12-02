"""Public-only UW-Madison submission-format service; it never grades labels."""

import csv
from email import policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path


COMPETITION_ID = "uw-madison-gi-tract-image-segmentation"
MAX_BODY_BYTES = 32 * 1024 * 1024
COLUMNS = ["id", "class", "predicted"]


def _rows(contents: bytes) -> list[dict[str, str]]:
    reader = csv.DictReader(io.StringIO(contents.decode("utf-8-sig"), newline=""))
    if reader.fieldnames != COLUMNS:
        raise ValueError("Expected exactly id,class,predicted columns")
    rows = list(reader)
    if not rows or any(None in row or any(value is None for value in row.values()) for row in rows):
        raise ValueError("Submission has missing or extra fields")
    return rows


def _valid_rle(value: str) -> bool:
    if not value.strip():
        return True
    parts = value.split()
    if len(parts) % 2 or any(not part.isdecimal() for part in parts):
        return False
    previous_end = 1
    for start_text, length_text in zip(parts[::2], parts[1::2]):
        start, length = int(start_text), int(length_text)
        if start < previous_end or length < 1:
            return False
        previous_end = start + length
    return True


def validate_submission(contents: bytes, sample_submission: Path) -> tuple[bool, str]:
    try:
        expected = _rows(sample_submission.read_bytes())
        pairs = [(row["id"], row["class"]) for row in expected]
        if len(pairs) != len(set(pairs)) or any(not all(pair) for pair in pairs):
            return False, "Invalid public sample-submission contract"
        rows = _rows(contents)
        if [(row["id"], row["class"]) for row in rows] != pairs:
            return False, "Submission rows do not match the public sample"
        if not all(_valid_rle(row["predicted"]) for row in rows):
            return False, "Invalid run-length encoded mask"
    except (OSError, UnicodeDecodeError, ValueError, csv.Error, TypeError):
        return False, "Submission or public sample is unreadable"
    return True, "Public UW-Madison submission format is valid"


def create_server(host: str, port: int, sample_submission: Path) -> ThreadingHTTPServer:
    if host != "127.0.0.1":
        raise ValueError("Format checker must bind to loopback")
    valid, reason = validate_submission(sample_submission.read_bytes(), sample_submission)
    if not valid:
        raise ValueError(f"Invalid public sample: {reason}")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, _format: str, *_args: object) -> None:
            return

        def _send(self, status: int, payload: dict[str, object]) -> None:
            body = json.dumps(payload).encode()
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
    sample = Path(os.environ["UW_MADISON_SAMPLE_SUBMISSION"])
    port = int(os.environ.get("UW_MADISON_FORMAT_PORT", "5001"))
    create_server("127.0.0.1", port, sample).serve_forever(poll_interval=0.5)


if __name__ == "__main__":
    main()
