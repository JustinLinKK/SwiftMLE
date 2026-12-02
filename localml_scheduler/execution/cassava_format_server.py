"""Loopback public submission-format checker for Cassava; not a grader."""

import csv
from email import policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path


COMPETITION_ID = "cassava-leaf-disease-classification"
MAX_BODY_BYTES = 4 * 1024 * 1024


def validate_submission(
    contents: bytes, sample_submission: Path, label_map: Path
) -> tuple[bool, str]:
    try:
        with sample_submission.open(newline="", encoding="utf-8-sig") as handle:
            sample_reader = csv.DictReader(handle)
            if sample_reader.fieldnames != ["image_id", "label"]:
                return False, "Invalid public sample-submission contract"
            expected_ids = [row["image_id"] for row in sample_reader]
        allowed_labels = json.loads(label_map.read_text(encoding="utf-8"))
        if (
            not expected_ids
            or len(expected_ids) != len(set(expected_ids))
            or any(not isinstance(image_id, str) or not image_id.strip() for image_id in expected_ids)
            or not isinstance(allowed_labels, dict)
            or not allowed_labels
            or any(not key.isdecimal() or str(int(key)) != key for key in allowed_labels)
        ):
            return False, "Invalid public Cassava contract"
        reader = csv.DictReader(io.StringIO(contents.decode("utf-8-sig"), newline=""))
        if reader.fieldnames != ["image_id", "label"]:
            return False, "Expected exactly image_id,label columns"
        rows = list(reader)
        if [row.get("image_id") for row in rows] != expected_ids:
            return False, "Submission IDs or row order do not match sample_submission.csv"
        if any(None in row or row.get("label") not in allowed_labels for row in rows):
            return False, "Labels must be integer classes from label_num_to_disease_map.json"
    except (OSError, UnicodeDecodeError, ValueError, KeyError, csv.Error, TypeError):
        return False, "Submission or public contract is unreadable"
    return True, "Public Cassava submission format is valid"


def create_server(
    host: str, port: int, sample_submission: Path, label_map: Path
) -> ThreadingHTTPServer:
    if host != "127.0.0.1":
        raise ValueError("Format checker must bind to loopback")
    valid, reason = validate_submission(sample_submission.read_bytes(), sample_submission, label_map)
    if not valid:
        raise ValueError(f"Invalid Cassava public contract: {reason}")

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
            valid, result = validate_submission(
                file_parts[0].get_payload(decode=True), sample_submission, label_map
            )
            self._send(200, {"is_valid": valid, "result": result})

    return ThreadingHTTPServer((host, port), Handler)


def main() -> None:
    sample = Path(os.environ["CASSAVA_SAMPLE_SUBMISSION"])
    labels = Path(os.environ["CASSAVA_LABEL_MAP"])
    port = int(os.environ.get("CASSAVA_FORMAT_PORT", "5001"))
    create_server("127.0.0.1", port, sample, labels).serve_forever(poll_interval=0.5)


if __name__ == "__main__":
    main()
