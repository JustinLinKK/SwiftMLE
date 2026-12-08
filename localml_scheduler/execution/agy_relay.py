"""Credential-isolated loopback relay for prompt-only Antigravity CLI (`agy`) calls."""

from __future__ import annotations

import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import os
from typing import Callable

from localml_scheduler.adapters.agy_cli import AgyInvocationError, AgyResult, run_agy_trusted


MAX_BODY_BYTES = 8 * 1024 * 1024
logger = logging.getLogger(__name__)


def create_server(
    host: str,
    port: int,
    relay_token: str,
    invoke: Callable[[str, dict | None], AgyResult],
) -> ThreadingHTTPServer:
    """Serve `agy` model calls without exposing host Antigravity credentials to containers."""
    if host != "127.0.0.1" or not relay_token:
        raise ValueError("AGY relay requires loopback binding and a token")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, _format: str, *_args: object) -> None:
            return

        def _send(self, status: int, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send(200, b'{"status":"ready"}')
            else:
                self._send(404, b'{"error":"not found"}')

        def do_POST(self) -> None:
            if self.path != "/v1/agy":
                self._send(404, b'{"error":"not found"}')
                return
            if not hmac.compare_digest(self.headers.get("Authorization", ""), f"Bearer {relay_token}"):
                self._send(401, b'{"error":"unauthorized"}')
                return
            try:
                size = int(self.headers.get("Content-Length", ""))
            except ValueError:
                self._send(411, b'{"error":"content length required"}')
                return
            if not 0 < size <= MAX_BODY_BYTES:
                self._send(413, b'{"error":"invalid request size"}')
                return
            try:
                payload = json.loads(self.rfile.read(size))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send(400, b'{"error":"invalid JSON"}')
                return
            if (
                not isinstance(payload, dict)
                or not isinstance(payload.get("prompt"), str)
                or not payload["prompt"].strip()
                or (payload.get("schema") is not None and not isinstance(payload["schema"], dict))
            ):
                self._send(400, b'{"error":"invalid request"}')
                return
            try:
                result = invoke(payload["prompt"], payload.get("schema"))
                body = json.dumps(
                    {
                        "text": result.text,
                        "data": result.data,
                        "input_tokens": result.input_tokens,
                        "output_tokens": result.output_tokens,
                        "duration_seconds": result.duration_seconds,
                    },
                    allow_nan=False,
                ).encode("utf-8")
            except AgyInvocationError as exc:
                logger.warning("AGY relay backend failed: %s", exc)
                self._send(502, b'{"error":"model invocation failed"}')
                return
            except ValueError:
                self._send(502, b'{"error":"model invocation failed"}')
                return
            self._send(200, body)

    return ThreadingHTTPServer((host, port), Handler)


def main() -> None:
    token = os.environ.get("AGY_RELAY_TOKEN", "")

    def invoke(prompt: str, schema: dict | None) -> AgyResult:
        return run_agy_trusted(prompt, schema=schema)

    server = create_server("127.0.0.1", int(os.environ.get("AGY_RELAY_PORT", "8004")), token, invoke)
    server.serve_forever(poll_interval=0.5)


if __name__ == "__main__":
    main()
