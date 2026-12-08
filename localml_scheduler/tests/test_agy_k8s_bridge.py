"""Unit tests for the Pod-to-host `agy` relay bridge (`0` external LLM calls)."""

from __future__ import annotations

import json
import os
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from localml_scheduler.adapters.agy_cli import AgyInvocationError, AgyResult, run_agy
from localml_scheduler.execution.agy_k8s_bridge import PodBridgeServer, serve_bridge_endpoint


def _fake_nonroot(monkeypatch: pytest.MonkeyPatch, uid: int = 1000) -> None:
    monkeypatch.setattr(os, "geteuid", lambda: uid)


def test_pod_bridge_roundtrip_text_and_schema(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_nonroot(monkeypatch)
    srv = PodBridgeServer(
        relay_token="relay-secret",
        bridge_token="bridge-secret",
        relay_port=0,
        bridge_port=0,
        poll_wait_s=0.5,
    )
    srv.start()
    stop_ev = threading.Event()

    def _mock_invoke(prompt: str, schema: dict | None) -> AgyResult:
        if schema is not None:
            obj = {"answer": f"ok:{prompt}"}
            return AgyResult(text=json.dumps(obj), data=obj, input_tokens=11, output_tokens=5, duration_seconds=0.1)
        return AgyResult(text=f"reply:{prompt}", data=None, input_tokens=9, output_tokens=4, duration_seconds=0.1)

    t = threading.Thread(
        target=serve_bridge_endpoint,
        args=(f"http://127.0.0.1:{srv.bridge_port}", "bridge-secret"),
        kwargs={"stop_event": stop_ev, "invoke": _mock_invoke, "workers": 2, "poll_timeout_s": 5.0},
        daemon=True,
    )
    t.start()
    try:
        monkeypatch.setenv("AGY_RELAY_URL", f"http://127.0.0.1:{srv.relay_port}")
        monkeypatch.setenv("AGY_RELAY_TOKEN", "relay-secret")

        r_text = run_agy("hello")
        assert r_text.text == "reply:hello"
        assert r_text.data is None

        schema = {
            "type": "object",
            "properties": {"answer": {"type": "string"}},
            "required": ["answer"],
            "additionalProperties": False,
        }
        r_json = run_agy("world", schema=schema)
        assert r_json.data == {"answer": "ok:world"}
        assert r_json.input_tokens == 11
    finally:
        stop_ev.set()
        srv.close()
        t.join(timeout=3)


def test_pod_bridge_rejects_wrong_tokens_and_maps_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_nonroot(monkeypatch)
    srv = PodBridgeServer(
        relay_token="relay-secret",
        bridge_token="bridge-secret",
        relay_port=0,
        bridge_port=0,
        poll_wait_s=0.2,
    )
    srv.start()
    stop_ev = threading.Event()

    def _failing_invoke(_prompt: str, _schema: dict | None) -> AgyResult:
        raise AgyInvocationError("simulated quota limit")

    t = threading.Thread(
        target=serve_bridge_endpoint,
        args=(f"http://127.0.0.1:{srv.bridge_port}", "bridge-secret"),
        kwargs={"stop_event": stop_ev, "invoke": _failing_invoke, "workers": 1, "poll_timeout_s": 5.0},
        daemon=True,
    )
    t.start()
    try:
        req = Request(
            f"http://127.0.0.1:{srv.bridge_port}/poll",
            headers={"Authorization": "Bearer wrong-token"},
        )
        with pytest.raises(HTTPError) as exc:
            urlopen(req, timeout=3)
        assert exc.value.code == 401

        monkeypatch.setenv("AGY_RELAY_URL", f"http://127.0.0.1:{srv.relay_port}")
        monkeypatch.setenv("AGY_RELAY_TOKEN", "relay-secret")
        monkeypatch.setattr(time, "sleep", lambda _s: None)
        with pytest.raises(AgyInvocationError, match="HTTP 502"):
            run_agy("fail-please")
    finally:
        stop_ev.set()
        srv.close()
        t.join(timeout=3)
