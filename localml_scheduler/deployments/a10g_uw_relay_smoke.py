"""Authenticated UW DeepSeek relay gate, run on the AWS host without exporting secrets."""

from __future__ import annotations

import argparse
import json
import subprocess
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


_SOURCES = {
    "mlevolve": (
        "lightning-a1-uw-madison-mlevolve-deepseek-baseline-20261018_142153",
        "DEEPSEEK_API_KEY", 8001,
    ),
    "mlmaster": (
        "lightning-a2-uw-madison-mlmaster-deepseek-baseline-20261018-1108",
        "MLMASTER_LOCAL_RELAY_TOKEN", 8002,
    ),
}


def load_scoped_relay_token(agent: str) -> str:
    """Read the stopped baseline's relay token into memory without reporting it."""
    if agent not in _SOURCES:
        raise ValueError("unsupported UW ablation agent")
    container, key, port = _SOURCES[agent]
    completed = subprocess.run(
        ["docker", "inspect", container], capture_output=True, text=True,
        timeout=10, check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError("stopped baseline credential source is unavailable")
    try:
        payload = json.loads(completed.stdout)
        if len(payload) != 1 or payload[0]["State"]["Running"] is not False:
            raise ValueError("baseline source is not stopped")
        if payload[0]["State"]["ExitCode"] != 0:
            raise ValueError("baseline source did not exit cleanly")
        env = dict(item.split("=", 1) for item in payload[0]["Config"]["Env"] if "=" in item)
        token = env[key]
        if not token:
            raise ValueError("scoped relay token is empty")
    except (KeyError, TypeError, IndexError, ValueError, json.JSONDecodeError):
        raise RuntimeError("stopped baseline credential source is invalid") from None
    return token


def run_smoke(agent: str) -> dict[str, str]:
    """Prove the prior scoped relay credential works; never return its value."""
    token = load_scoped_relay_token(agent)
    port = _SOURCES[agent][2]

    request = Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps({
            "model": "deepseek-flash",
            "messages": [{"role": "user", "content": "Reply with OK."}],
            "max_tokens": 2,
            "temperature": 0,
        }).encode("utf-8"),
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=60) as response:
            answer = json.loads(response.read())
            if response.status != 200 or not isinstance(answer.get("choices"), list) or not answer["choices"]:
                raise ValueError("no model choice")
    except (HTTPError, URLError, TimeoutError, OSError, ValueError, json.JSONDecodeError):
        raise RuntimeError("authenticated relay smoke failed") from None
    return {"model": "deepseek-flash", "status": "ready"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check the local scoped UW DeepSeek relay")
    parser.add_argument("agent", choices=sorted(_SOURCES))
    args = parser.parse_args(argv)
    print(json.dumps(run_smoke(args.agent), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
