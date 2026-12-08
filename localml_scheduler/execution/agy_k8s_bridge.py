"""Bridge Nautilus Pod loopback `/v1/agy` calls back to host Antigravity CLI (`agy`).

Nautilus Pods hold no Antigravity credentials and stay isolated behind Kubernetes networking.
Inside the Pod, `PodBridgeServer` binds two loopback-only HTTP servers:
1. `127.0.0.1:<relay_port>` implementing `POST /v1/agy` (`relay_token`) for `agy_cli.py`.
2. `127.0.0.1:<bridge_port>` implementing `GET /poll` + `POST /complete` (`bridge_token`).

On the host with signed-in `agy`, `watch_pods` runs `kubectl port-forward` to each running
matching Pod, long-polls `/poll`, invokes `run_agy_trusted`, and posts results to `/complete`.
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import hmac
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import os
import secrets
import socket
import subprocess
import sys
import threading
import time
from typing import Callable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import uuid

from localml_scheduler.adapters.agy_cli import AgyInvocationError, AgyResult, run_agy_trusted

DEFAULT_BRIDGE_PORT = 48712
MAX_BODY_BYTES = 8 * 1024 * 1024
logger = logging.getLogger(__name__)


@dataclass
class _PendingRequest:
    req_id: str
    prompt: str
    schema: dict | None
    event: threading.Event = field(default_factory=threading.Event)
    http_status: int = 502
    body_bytes: bytes = b'{"error":"model invocation failed"}'


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _send_json(handler: BaseHTTPRequestHandler, status: int, body: bytes) -> None:
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def _read_json_body(handler: BaseHTTPRequestHandler) -> dict | None:
    try:
        size = int(handler.headers.get("Content-Length", ""))
    except ValueError:
        _send_json(handler, 411, b'{"error":"content length required"}')
        return None
    if not 0 < size <= MAX_BODY_BYTES:
        _send_json(handler, 413, b'{"error":"invalid request size"}')
        return None
    try:
        payload = json.loads(handler.rfile.read(size))
    except (UnicodeDecodeError, json.JSONDecodeError):
        _send_json(handler, 400, b'{"error":"invalid JSON"}')
        return None
    if not isinstance(payload, dict):
        _send_json(handler, 400, b'{"error":"invalid request"}')
        return None
    return payload


def _check_bearer(handler: BaseHTTPRequestHandler, token: str) -> bool:
    if hmac.compare_digest(handler.headers.get("Authorization", ""), f"Bearer {token}"):
        return True
    _send_json(handler, 401, b'{"error":"unauthorized"}')
    return False


class _RequestQueue:
    """Thread-safe queue pairing Pod `/v1/agy` callers with host `/poll` + `/complete` workers."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._pending: deque[_PendingRequest] = deque()
        self._inflight: dict[str, _PendingRequest] = {}
        self._closed = False

    def submit(self, prompt: str, schema: dict | None, timeout_seconds: float) -> tuple[int, bytes]:
        item = _PendingRequest(req_id=uuid.uuid4().hex, prompt=prompt, schema=schema)
        with self._cond:
            if self._closed:
                return 502, b'{"error":"bridge closed"}'
            self._pending.append(item)
            self._cond.notify()

        finished = item.event.wait(timeout=timeout_seconds)
        with self._lock:
            self._inflight.pop(item.req_id, None)
            if not finished:
                try:
                    self._pending.remove(item)
                except ValueError:
                    pass
                return 502, b'{"error":"model invocation timed out"}'
            return item.http_status, item.body_bytes

    def poll(self, wait_seconds: float) -> dict | None:
        deadline = time.monotonic() + max(0.0, wait_seconds)
        with self._cond:
            while not self._pending and not self._closed:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._cond.wait(timeout=remaining)
            if self._closed or not self._pending:
                return None
            item = self._pending.popleft()
            self._inflight[item.req_id] = item
            return {"req_id": item.req_id, "prompt": item.prompt, "schema": item.schema}

    def complete(self, req_id: str, http_status: int, payload: dict) -> bool:
        body_bytes = json.dumps(payload, allow_nan=False).encode("utf-8")
        with self._lock:
            item = self._inflight.pop(req_id, None)
            if item is None:
                return False
            item.http_status = http_status
            item.body_bytes = body_bytes
            item.event.set()
            return True

    def close(self) -> None:
        with self._cond:
            self._closed = True
            while self._pending:
                item = self._pending.popleft()
                item.http_status = 502
                item.body_bytes = b'{"error":"bridge closed"}'
                item.event.set()
            for item in list(self._inflight.values()):
                item.http_status = 502
                item.body_bytes = b'{"error":"bridge closed"}'
                item.event.set()
            self._inflight.clear()
            self._cond.notify_all()


class PodBridgeServer:
    """Pod-side dual loopback servers bridging `/v1/agy` to `/poll` + `/complete`."""

    def __init__(
        self,
        *,
        relay_token: str,
        bridge_token: str,
        relay_port: int = 0,
        bridge_port: int = DEFAULT_BRIDGE_PORT,
        request_timeout_s: float = 1250.0,
        poll_wait_s: float = 20.0,
    ) -> None:
        if not relay_token or not bridge_token:
            raise ValueError("Both relay_token and bridge_token must be non-empty")
        self.queue = _RequestQueue()
        self.relay_token = relay_token
        self.bridge_token = bridge_token
        self.request_timeout_s = request_timeout_s
        self.poll_wait_s = poll_wait_s
        self.relay_server = self._make_relay_server(relay_port)
        self.bridge_server = self._make_bridge_server(bridge_port)
        self.relay_port = int(self.relay_server.server_address[1])
        self.bridge_port = int(self.bridge_server.server_address[1])
        self._threads: list[threading.Thread] = []

    def _make_relay_server(self, port: int) -> ThreadingHTTPServer:
        parent = self

        class RelayHandler(BaseHTTPRequestHandler):
            def log_message(self, _format: str, *_args: object) -> None:
                return

            def do_GET(self) -> None:
                if self.path == "/health":
                    _send_json(self, 200, b'{"status":"ready"}')
                else:
                    _send_json(self, 404, b'{"error":"not found"}')

            def do_POST(self) -> None:
                if self.path != "/v1/agy":
                    _send_json(self, 404, b'{"error":"not found"}')
                    return
                if not _check_bearer(self, parent.relay_token):
                    return
                payload = _read_json_body(self)
                if payload is None:
                    return
                prompt = payload.get("prompt")
                schema = payload.get("schema")
                if not isinstance(prompt, str) or not prompt.strip() or (
                    schema is not None and not isinstance(schema, dict)
                ):
                    _send_json(self, 400, b'{"error":"invalid request"}')
                    return
                status, body = parent.queue.submit(prompt, schema, parent.request_timeout_s)
                _send_json(self, status, body)

        return ThreadingHTTPServer(("127.0.0.1", port), RelayHandler)

    def _make_bridge_server(self, port: int) -> ThreadingHTTPServer:
        parent = self

        class BridgeHandler(BaseHTTPRequestHandler):
            def log_message(self, _format: str, *_args: object) -> None:
                return

            def do_GET(self) -> None:
                if not _check_bearer(self, parent.bridge_token):
                    return
                if self.path == "/health":
                    _send_json(self, 200, b'{"status":"ready"}')
                    return
                if self.path == "/poll":
                    item = parent.queue.poll(parent.poll_wait_s)
                    if item is None:
                        self.send_response(204)
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    _send_json(self, 200, json.dumps(item, allow_nan=False).encode("utf-8"))
                    return
                _send_json(self, 404, b'{"error":"not found"}')

            def do_POST(self) -> None:
                if self.path != "/complete":
                    _send_json(self, 404, b'{"error":"not found"}')
                    return
                if not _check_bearer(self, parent.bridge_token):
                    return
                payload = _read_json_body(self)
                if payload is None:
                    return
                req_id = payload.get("req_id")
                status = payload.get("http_status")
                body = payload.get("payload")
                if not isinstance(req_id, str) or not isinstance(status, int) or not isinstance(body, dict):
                    _send_json(self, 400, b'{"error":"invalid completion payload"}')
                    return
                if not parent.queue.complete(req_id, status, body):
                    _send_json(self, 404, b'{"error":"unknown req_id"}')
                    return
                _send_json(self, 200, b'{"ok":true}')

        return ThreadingHTTPServer(("127.0.0.1", port), BridgeHandler)

    def start(self) -> None:
        for name, srv in (("agy-pod-relay", self.relay_server), ("agy-pod-bridge", self.bridge_server)):
            t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.2}, daemon=True, name=name)
            t.start()
            self._threads.append(t)

    def close(self) -> None:
        self.queue.close()
        for srv in (self.relay_server, self.bridge_server):
            srv.shutdown()
            srv.server_close()


def _http_json(
    url: str,
    *,
    token: str,
    method: str = "GET",
    payload: dict | None = None,
    timeout: float = 30.0,
) -> tuple[int, dict | None]:
    headers = {"Authorization": f"Bearer {token}"}
    data = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload, allow_nan=False).encode("utf-8")
    req = Request(url, data=data, headers=headers, method=method)
    with urlopen(req, timeout=timeout) as resp:
        if resp.status == 204:
            return 204, None
        raw = resp.read()
        return resp.status, (json.loads(raw) if raw else None)


def _format_agy_response(
    invoke: Callable[[str, dict | None], AgyResult],
    prompt: str,
    schema: dict | None,
) -> tuple[int, dict]:
    try:
        res = invoke(prompt, schema)
        return 200, {
            "text": res.text,
            "data": res.data,
            "input_tokens": res.input_tokens,
            "output_tokens": res.output_tokens,
            "duration_seconds": res.duration_seconds,
        }
    except (AgyInvocationError, ValueError) as exc:
        logger.warning("AGY host bridge call failed: %s", exc)
        return 502, {"error": "model invocation failed"}


def serve_bridge_endpoint(
    base_url: str,
    bridge_token: str,
    *,
    stop_event: threading.Event,
    invoke: Callable[[str, dict | None], AgyResult] = lambda p, s: run_agy_trusted(p, schema=s),
    workers: int = 4,
    poll_timeout_s: float = 30.0,
) -> None:
    """Run concurrent poll->agy->complete worker loops against `base_url` until `stop_event`."""

    def _worker() -> None:
        while not stop_event.is_set():
            try:
                status, job = _http_json(f"{base_url}/poll", token=bridge_token, timeout=poll_timeout_s)
            except (HTTPError, URLError, http.client.HTTPException, OSError, json.JSONDecodeError, ValueError):
                stop_event.wait(timeout=2.0)
                continue
            if status != 200 or not isinstance(job, dict):
                continue
            http_status, body = _format_agy_response(invoke, str(job["prompt"]), job.get("schema"))
            for attempt in range(6):
                try:
                    _http_json(
                        f"{base_url}/complete",
                        token=bridge_token,
                        method="POST",
                        payload={"req_id": job["req_id"], "http_status": http_status, "payload": body},
                        timeout=15.0,
                    )
                    break
                except HTTPError as exc:
                    if exc.code == 404:
                        break
                    stop_event.wait(timeout=min(2 ** attempt, 10))
                except (URLError, http.client.HTTPException, OSError, ValueError):
                    stop_event.wait(timeout=min(2 ** attempt, 10))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_worker) for _ in range(workers)]
        for fut in futures:
            fut.result()


def _pod_worker(
    namespace: str,
    pod_name: str,
    pod_port: int,
    bridge_token: str,
    workers: int,
    stop_event: threading.Event,
) -> None:
    """Maintain `kubectl port-forward` + bridge pollers for one Nautilus Pod until exit."""
    local_port = _free_port()
    base_url = f"http://127.0.0.1:{local_port}"
    env = os.environ.copy()
    env["PATH"] = f"/home/yufan/.local/bin:{env.get('PATH', '')}"

    pf_proc: subprocess.Popen[str] | None = None
    pf_stop = threading.Event()

    def _keep_port_forward() -> None:
        nonlocal pf_proc
        while not stop_event.is_set() and not pf_stop.is_set():
            cmd = ["kubectl", "-n", namespace, "port-forward", f"pod/{pod_name}", f"{local_port}:{pod_port}"]
            pf_proc = subprocess.Popen(
                cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True
            )
            pf_proc.wait()
            if not stop_event.is_set() and not pf_stop.is_set():
                time.sleep(3.0)

    pf_thread = threading.Thread(target=_keep_port_forward, daemon=True, name=f"pf-{pod_name}")
    pf_thread.start()
    try:
        serve_bridge_endpoint(base_url, bridge_token, stop_event=stop_event, workers=workers)
    finally:
        pf_stop.set()
        if pf_proc is not None and pf_proc.poll() is None:
            pf_proc.terminate()
            try:
                pf_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pf_proc.kill()


def watch_pods(
    *,
    namespace: str,
    selector: str,
    bridge_token: str,
    pod_port: int = DEFAULT_BRIDGE_PORT,
    workers_per_pod: int = 4,
) -> int:
    """Attach `agy` host bridge workers to every Running Nautilus Pod matching `selector`."""
    env = os.environ.copy()
    env["PATH"] = f"/home/yufan/.local/bin:{env.get('PATH', '')}"
    active: dict[str, tuple[threading.Event, threading.Thread]] = {}
    saw_any = False

    while True:
        try:
            raw = subprocess.check_output(
                ["kubectl", "-n", namespace, "get", "pods", "-l", selector, "-o", "json"],
                env=env,
                text=True,
                timeout=30,
            )
            items = json.loads(raw).get("items", [])
        except Exception as exc:
            logger.warning("Failed listing pods for %s: %s", selector, exc)
            time.sleep(10)
            continue

        running_names = {
            item["metadata"]["name"]
            for item in items
            if item.get("status", {}).get("phase") == "Running"
        }
        if running_names:
            saw_any = True

        for pod_name in sorted(running_names):
            if pod_name not in active:
                stop_ev = threading.Event()
                t = threading.Thread(
                    target=_pod_worker,
                    args=(namespace, pod_name, pod_port, bridge_token, workers_per_pod, stop_ev),
                    daemon=True,
                    name=f"bridge-{pod_name}",
                )
                t.start()
                active[pod_name] = (stop_ev, t)
                logger.info("Attached agy k8s bridge to pod %s", pod_name)

        for pod_name in list(active):
            if pod_name not in running_names:
                stop_ev, t = active.pop(pod_name)
                stop_ev.set()
                logger.info("Detached agy k8s bridge from finished pod %s", pod_name)

        if saw_any and not running_names and all(
            item.get("status", {}).get("phase") in {"Succeeded", "Failed"} for item in items
        ):
            logger.info("All bridged pods reached terminal phase; exiting.")
            return 0
        time.sleep(10)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--namespace", default="ecepxie")
    parser.add_argument("--selector", default="method=Baseline,model=hydrogen")
    parser.add_argument("--pod-port", type=int, default=DEFAULT_BRIDGE_PORT)
    parser.add_argument("--workers-per-pod", type=int, default=4)
    parser.add_argument("--secret-name", default="swiftmle-agy-bridge")
    args = parser.parse_args()

    token = os.environ.get("AGY_BRIDGE_TOKEN", "").strip()
    if not token:
        env = os.environ.copy()
        env["PATH"] = f"/home/yufan/.local/bin:{env.get('PATH', '')}"
        token = subprocess.check_output(
            ["kubectl", "-n", args.namespace, "get", "secret", args.secret_name,
             "-o", "jsonpath={.data.BRIDGE_TOKEN}"],
            env=env,
            text=True,
            timeout=20,
        )
        import base64
        token = base64.b64decode(token).decode("utf-8").strip()
    if not token:
        raise RuntimeError("Missing bridge token")
    return watch_pods(
        namespace=args.namespace,
        selector=args.selector,
        bridge_token=token,
        pod_port=args.pod_port,
        workers_per_pod=args.workers_per_pod,
    )


if __name__ == "__main__":
    raise SystemExit(main())
