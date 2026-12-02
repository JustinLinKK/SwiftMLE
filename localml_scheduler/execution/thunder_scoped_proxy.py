"""Loopback transport for Thunder: keep a scoped relay token off GPU processes."""

from __future__ import annotations

from collections.abc import Callable
import ctypes
import os
from pathlib import Path
import re
from urllib.parse import urlsplit

from . import deepseek_relay


_TOKEN = re.compile(r"[0-9a-f]{64}\Z")


def validate_upstream_url(url: str) -> str:
    parsed = urlsplit(url)
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or not parsed.hostname.endswith(".trycloudflare.com")
        or parsed.username is not None
        or parsed.password is not None
        or parsed.port is not None
        or parsed.path != "/v1/chat/completions"
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("scoped upstream must be the HTTPS completion endpoint")
    return url


def read_upstream_file(path: Path) -> str:
    if (
        not path.is_absolute()
        or path.is_symlink()
        or path.stat().st_mode & 0o077
        or path.parent.stat().st_mode & 0o077
    ):
        raise ValueError("upstream URL must be in a private file and directory")
    return validate_upstream_url(path.read_text(encoding="ascii").strip())


def consume_token(path: Path) -> str:
    if not path.is_absolute() or path.stat().st_mode & 0o077:
        raise ValueError("scoped token must be in a private absolute-path file")
    token = path.read_text(encoding="ascii").strip()
    path.unlink()
    if not _TOKEN.fullmatch(token):
        raise ValueError("invalid scoped relay token")
    return token


def create_scoped_server(host: str, port: int, token: str, upstream_url: str | Callable[[], str]):
    if callable(upstream_url):
        return deepseek_relay.create_server(host, port, "relay-scoped", token, provider_url_getter=upstream_url)
    deepseek_relay.PROVIDER_URL = upstream_url
    return deepseek_relay.create_server(host, port, "relay-scoped", token)


def main() -> None:
    upstream_file = os.environ.get("THUNDER_SCOPED_UPSTREAM_URL_FILE")
    if upstream_file:
        upstream_path = Path(upstream_file)
        read_upstream_file(upstream_path)
        upstream_url = lambda: read_upstream_file(upstream_path)
    else:
        upstream_url = validate_upstream_url(os.environ["THUNDER_SCOPED_UPSTREAM_URL"])
    token_path = Path(os.environ["THUNDER_SCOPED_TOKEN_FILE"])
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(4, 0, 0, 0, 0) != 0:  # PR_SET_DUMPABLE: proxy does not use CUDA.
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    token = consume_token(token_path)
    server = create_scoped_server("127.0.0.1", 18002, token, upstream_url)
    server.serve_forever(poll_interval=0.5)


if __name__ == "__main__":
    main()
