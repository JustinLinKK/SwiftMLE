"""Scoped Thunder-to-local Codex transport without GPU-worker credentials."""

from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from localml_scheduler.adapters.codex_cli import CodexInvocationError, CodexResult
from . import codex_relay
from .thunder_scoped_proxy import consume_token


def validate_upstream_url(url: str) -> str:
    parsed = urlsplit(url)
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or not parsed.hostname.endswith(".trycloudflare.com")
        or parsed.username is not None
        or parsed.password is not None
        or parsed.port is not None
        or parsed.path != "/v1/codex"
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("scoped Codex upstream must be the HTTPS Codex endpoint")
    return url


def create_scoped_server(host: str, port: int, token: str, upstream_url: str):
    def invoke(prompt: str, schema: dict | None) -> CodexResult:
        body = json.dumps({"prompt": prompt, "schema": schema}).encode("utf-8")
        request = Request(
            upstream_url,
            data=body,
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
            },
        )
        try:
            with urlopen(request, timeout=900) as response:
                result = json.load(response)
        except (HTTPError, URLError, OSError, ValueError) as exc:
            raise CodexInvocationError("scoped Codex upstream failed") from exc
        if (
            not isinstance(result, dict)
            or not isinstance(result.get("text"), str)
            or (result.get("data") is not None and not isinstance(result["data"], dict))
        ):
            raise CodexInvocationError("scoped Codex upstream returned an invalid result")
        return CodexResult(text=result["text"], data=result.get("data"))

    return codex_relay.create_server(host, port, "relay-scoped", invoke)


def main() -> None:
    upstream_url = validate_upstream_url(os.environ["THUNDER_CODEX_UPSTREAM_URL"])
    token_path = Path(os.environ["THUNDER_CODEX_TOKEN_FILE"])
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(4, 0, 0, 0, 0) != 0:  # PR_SET_DUMPABLE: proxy does not use CUDA.
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    token = consume_token(token_path)
    server = create_scoped_server("127.0.0.1", 18003, token, upstream_url)
    server.serve_forever(poll_interval=0.5)


if __name__ == "__main__":
    main()
