"""Loopback-only DeepSeek relay for untrusted candidate containers.

The provider key stays in this separate container; the experiment receives
only a short-lived relay token. This is transport isolation, not a model proxy
or a replacement for candidate-user process isolation.
"""

from __future__ import annotations

from collections.abc import Callable
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from urllib.error import HTTPError
from urllib.request import Request, urlopen


PROVIDER_URL = "https://api.deepseek.com/chat/completions"
MAX_BODY_BYTES = 8 * 1024 * 1024


def create_server(
    host: str,
    port: int,
    relay_token: str,
    provider_key: str,
    provider_url_getter: Callable[[], str] | None = None,
) -> ThreadingHTTPServer:
    if host != "127.0.0.1" or not relay_token or not provider_key:
        raise ValueError("The relay requires loopback binding and both credentials")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, _format: str, *_args: object) -> None:
            # Request paths and headers are intentionally not logged.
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
            if self.path != "/v1/chat/completions":
                self._send(404, b'{"error":"not found"}')
                return
            supplied = self.headers.get("Authorization", "")
            if not hmac.compare_digest(supplied, f"Bearer {relay_token}"):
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
            body = self.rfile.read(size)
            try:
                payload = json.loads(body)
            except json.JSONDecodeError:
                self._send(400, b'{"error":"invalid JSON"}')
                return
            if not isinstance(payload, dict) or payload.get("model") != "deepseek-flash":
                self._send(400, b'{"error":"unsupported request"}')
                return
            try:
                request = Request(
                    provider_url_getter() if provider_url_getter is not None else PROVIDER_URL,
                    data=body,
                    headers={"Authorization": f"Bearer {provider_key}", "Content-Type": "application/json"},
                    method="POST",
                )
                with urlopen(request, timeout=900) as response:
                    if payload.get("stream") is True:
                        self.send_response(response.status)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Cache-Control", "no-cache")
                        self.end_headers()
                        while line := response.readline():
                            self.wfile.write(line)
                            self.wfile.flush()
                        self.close_connection = True
                    else:
                        self._send(response.status, response.read())
            except HTTPError as error:
                self._send(error.code, error.read())
            except (OSError, ValueError):
                self._send(502, b'{"error":"upstream unavailable"}')

    return ThreadingHTTPServer((host, port), Handler)


def main() -> None:
    server = create_server(
        "127.0.0.1",
        int(os.environ.get("MLMASTER_RELAY_PORT", "8002")),
        os.environ.get("MLMASTER_LOCAL_RELAY_TOKEN", ""),
        os.environ.get("DEEPSEEK_API_KEY", ""),
    )
    server.serve_forever(poll_interval=0.5)


if __name__ == "__main__":
    main()
