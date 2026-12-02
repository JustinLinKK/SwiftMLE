"""Private, bounded-concurrency host socket for isolated GPU execution.

The trusted host starts this service with a fixed policy. Controller containers
receive only its Unix socket, never the Docker socket or Codex credentials.
"""

from __future__ import annotations

import argparse
import base64
from collections import deque
from hashlib import sha256
import json
import logging
import math
import os
import re
from pathlib import Path
import select
import signal
import socket
import socketserver
import stat
import subprocess
import time
from threading import BoundedSemaphore, Condition, Event, Lock, Thread
from collections.abc import Callable

from localml_scheduler.execution.candidate_container import (
    CandidateContainerPolicy,
    CandidateResult,
    inspect_candidate_handle,
    inspect_candidate_process,
    run_candidate,
    validated_candidate_env,
)
from localml_scheduler.execution.candidate_memory_evidence import (
    CandidateMemoryEvidence, CandidateMemorySample, read_cgroup_memory,
    read_gpu_process_memory_mib,
)
from localml_scheduler.execution.process_utils import CandidateWorkspaceAccess


MAX_REQUEST_BYTES = 4096
LOGGER = logging.getLogger(__name__)


class CandidateMemoryGate:
    """Reserve conservative whole-candidate GPU memory across both runner routes."""

    def __init__(self, *, memory_budget_mb: float, fallback_peak_mb: float):
        for value in (memory_budget_mb, fallback_peak_mb):
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value <= 0):
                raise ValueError("GPU memory reservation must be positive and finite")
        if fallback_peak_mb > memory_budget_mb:
            raise ValueError("candidate peak exceeds GPU memory budget")
        self._budget = float(memory_budget_mb)
        self._peak = float(fallback_peak_mb)
        self._used = 0.0
        self._lock = Lock()

    def try_acquire(self) -> bool:
        with self._lock:
            if self._used + self._peak > self._budget:
                return False
            self._used += self._peak
            return True

    def release(self) -> None:
        with self._lock:
            if self._used < self._peak:
                raise ValueError("GPU memory reservation was not held")
            self._used -= self._peak


def archive_candidate_source(workspace: Path, node_id: str, source: str) -> None:
    """Preserve a direct-run script without following links or overwriting evidence."""
    if re.fullmatch(r"[A-Za-z0-9_-]+", node_id) is None:
        raise ValueError("unsafe candidate node identity")
    archive_root = Path(workspace) / "direct_sources"
    archive_root.mkdir(mode=0o700, exist_ok=True)
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    root_fd = os.open(archive_root, flags)
    try:
        os.mkdir(node_id, mode=0o700, dir_fd=root_fd)
        node_fd = os.open(node_id, flags, dir_fd=root_fd)
        try:
            archive_fd = os.open("runfile.py", os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                                 0o600, dir_fd=node_fd)
            with os.fdopen(archive_fd, "w") as stream:
                stream.write(source)
        finally:
            os.close(node_fd)
    finally:
        os.close(root_fd)


def prepare_candidate_workspace(workspace: Path) -> None:
    """Allow the isolated group to write only agent output directories."""
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    workspace_fd = os.open(workspace, flags)
    try:
        workspace_stat = os.fstat(workspace_fd)
        if workspace_stat.st_gid != 1000:
            raise ValueError("candidate workspace must belong to group 1000")
        os.fchmod(workspace_fd, stat.S_IMODE(workspace_stat.st_mode) | 0o070)
        for name in ("working", "submission"):
            try:
                output_fd = os.open(name, flags, dir_fd=workspace_fd)
            except FileNotFoundError:
                continue
            try:
                output_stat = os.fstat(output_fd)
                if output_stat.st_gid != 1000:
                    raise ValueError("candidate output directory must belong to group 1000")
                os.fchmod(output_fd, stat.S_IMODE(output_stat.st_mode) | 0o070)
            finally:
                os.close(output_fd)
    finally:
        os.close(workspace_fd)


def create_candidate_server(
    address: Path,
    policy: CandidateContainerPolicy,
    *,
    max_timeout_seconds: float,
    max_parallel_run: int = 3,
    memory_budget_mb: float | None = None,
    fallback_peak_mb: float | None = None,
) -> socketserver.UnixStreamServer:
    """Bind a private socket outside candidate-visible mounts; cap live candidates."""
    if not math.isfinite(max_timeout_seconds) or max_timeout_seconds <= 0:
        raise ValueError("maximum candidate timeout must be positive and finite")
    if type(max_parallel_run) is not int or max_parallel_run < 1:
        raise ValueError("max_parallel_run must be a positive integer")
    if (memory_budget_mb is None) != (fallback_peak_mb is None):
        raise ValueError("GPU memory budget and peak must be supplied together")
    memory_gate = (CandidateMemoryGate(memory_budget_mb=memory_budget_mb, fallback_peak_mb=fallback_peak_mb)
                   if memory_budget_mb is not None else None)
    address = Path(address)
    parent = address.parent.resolve(strict=True)
    if not parent.is_dir() or stat.S_IMODE(parent.stat().st_mode) & 0o077:
        raise ValueError("candidate control directory must be private")
    for exposed in (policy.project_root, policy.dataset_root):
        if parent.is_relative_to(exposed.resolve(strict=True)):
            raise ValueError("candidate control socket must be outside candidate mounts")
    if address.exists() or address.is_symlink():
        raise ValueError("candidate control socket already exists")
    slots = BoundedSemaphore(max_parallel_run)
    probe_slots = BoundedSemaphore(1)
    admission = Condition()
    waiting: deque[object] = deque()
    stopping = Event()
    active_nodes: set[str] = set()
    active_lock = Lock()
    capture_memory = bool(getattr(policy, "enable_v511_training_receipts", False))
    evidence_dir = parent / "evidence"
    if capture_memory:
        evidence_dir.mkdir(mode=0o700, exist_ok=True)
        if evidence_dir.is_symlink() or stat.S_IMODE(evidence_dir.stat().st_mode) & 0o077:
            raise ValueError("candidate evidence directory must be private")

    class Handler(socketserver.BaseRequestHandler):
        def handle(self) -> None:
            connection: socket.socket = self.request
            connection.settimeout(5)
            try:
                request = bytearray()
                while len(request) <= MAX_REQUEST_BYTES:
                    part = connection.recv(1)
                    if not part:
                        return
                    if part == b"\n":
                        break
                    request.extend(part)
                else:
                    raise ValueError("candidate request too large")
                payload = json.loads(request)
                if isinstance(payload, dict) and set(payload) == {"action", "script", "source_sha256"}:
                    if payload["action"] != "probe_loader" or not capture_memory:
                        raise ValueError("loader probe is not enabled")
                    relative = Path(payload["script"])
                    identity = payload["source_sha256"]
                    if (not isinstance(payload["script"], str) or relative.is_absolute()
                            or not relative.parts or ".." in relative.parts
                            or not isinstance(identity, str) or not re.fullmatch(r"[0-9a-f]{64}", identity)):
                        raise ValueError("invalid loader probe source identity")
                    source = policy.run_root / relative
                    policy.docker_command(source.parent.name, source)
                    if sha256(source.read_bytes()).hexdigest() != identity:
                        raise ValueError("loader probe source changed")
                    available_kib = next((int(line.split()[1]) for line in
                                          Path("/proc/meminfo").read_text().splitlines()
                                          if line.startswith("MemAvailable:")), 0)
                    if available_kib < 4 * 1024 * 1024 or not probe_slots.acquire(blocking=False):
                        raise ValueError("loader probe host memory or slot unavailable")
                    try:
                        from localml_scheduler.adapters.v511_loader_probe import probe_loader_length

                        evidence = probe_loader_length(
                            source=source, project_root=policy.project_root,
                            public_data_root=policy.dataset_root,
                            image=policy.image, image_sha256=policy.image.rsplit("@", 1)[-1],
                            docker_executable=policy.docker_executable,
                        )
                    finally:
                        probe_slots.release()
                    connection.sendall(json.dumps({"event": "loader_probe", "evidence": evidence}).encode() + b"\n")
                    return
                if not isinstance(payload, dict) or set(payload) not in (
                    {"node_id", "script", "timeout_seconds"},
                    {"node_id", "script", "timeout_seconds", "candidate_env"},
                    {"node_id", "script", "timeout_seconds", "stream"},
                    {"node_id", "script", "timeout_seconds", "candidate_env", "stream"},
                    {"node_id", "script", "timeout_seconds", "stream", "start_events"},
                    {"node_id", "script", "timeout_seconds", "candidate_env", "stream", "start_events"},
                ):
                    raise ValueError("candidate request fields are invalid")
                node_id = payload["node_id"]
                script = payload["script"]
                timeout = payload["timeout_seconds"]
                candidate_env = validated_candidate_env(payload.get("candidate_env"))
                stream = payload.get("stream", False)
                start_events = payload.get("start_events", False)
                if type(stream) is not bool or type(start_events) is not bool or (start_events and not stream):
                    raise ValueError("candidate stream option is invalid")
                if not isinstance(node_id, str) or not isinstance(script, str):
                    raise ValueError("candidate identity or script is invalid")
                if type(timeout) not in (int, float) or not math.isfinite(timeout):
                    raise ValueError("candidate timeout is invalid")
                if timeout <= 0 or timeout > max_timeout_seconds:
                    raise ValueError("candidate timeout exceeds trusted limit")
                relative = Path(script)
                if relative.is_absolute() or not relative.parts or ".." in relative.parts:
                    raise ValueError("candidate script must be run-relative")
                ticket = object()
                memory_held = False
                slot_held = False
                with admission:
                    waiting.append(ticket)
                try:
                    try:
                        while not stopping.is_set():
                            if select.select([connection], [], [], 0)[0]:
                                return  # disconnected while queued; never launch it
                            with admission:
                                if waiting[0] is ticket and slots.acquire(blocking=False):
                                    if memory_gate is None or memory_gate.try_acquire():
                                        memory_held = memory_gate is not None
                                        slot_held = True
                                        waiting.popleft()
                                        admission.notify_all()
                                        break
                                    slots.release()
                                admission.wait(timeout=0.2)
                        else:
                            return
                    finally:
                        with admission:
                            if ticket in waiting:
                                waiting.remove(ticket)
                                admission.notify_all()
                    if stopping.is_set() or select.select([connection], [], [], 0)[0]:
                        return
                    with active_lock:
                        if node_id in active_nodes:
                            raise ValueError("duplicate active candidate node ID")
                        active_nodes.add(node_id)
                    try:
                        source = policy.run_root / relative
                        memory_evidence = None
                        monitor_stop = Event()
                        monitor_thread = None
                        original_source_sha = None
                        if capture_memory:
                            policy.docker_command(node_id, source)
                            original_source_sha = sha256(source.read_bytes()).hexdigest()
                            memory_evidence = CandidateMemoryEvidence(
                                node_id=node_id, source_sha256=original_source_sha,
                                image_sha256=policy.image,
                            )

                        def forward_output(name: str, data: bytes) -> None:
                            frame = {
                                "event": "output", "stream": name,
                                "data": base64.b64encode(data).decode("ascii"),
                            }
                            connection.sendall(json.dumps(frame).encode("utf-8") + b"\n")

                        def forward_started(pid: int) -> None:
                            nonlocal monitor_thread
                            if start_events:
                                connection.sendall(json.dumps({"event": "started", "pid": pid}).encode("utf-8") + b"\n")
                            if memory_evidence is None:
                                return
                            try:
                                cgroup, peak, limit = read_cgroup_memory(pid)
                                memory_evidence.observe(CandidateMemorySample(cgroup, peak, limit, None))
                            except (OSError, ValueError) as error:
                                LOGGER.warning("candidate memory observation unavailable for %s: %s", node_id, error)
                                return

                            def observe_memory() -> None:
                                while not monitor_stop.is_set():
                                    try:
                                        cgroup, peak, limit = read_cgroup_memory(pid)
                                        try:
                                            gpu = read_gpu_process_memory_mib(pid)
                                        except (OSError, ValueError, subprocess.SubprocessError) as error:
                                            LOGGER.debug("GPU memory sample unavailable for %s: %s", node_id, error)
                                            gpu = None
                                        memory_evidence.observe(CandidateMemorySample(cgroup, peak, limit, gpu))
                                    except (OSError, ValueError) as error:
                                        LOGGER.debug("candidate memory sampling ended for %s: %s", node_id, error)
                                        return
                                    monitor_stop.wait(0.5)

                            monitor_thread = Thread(target=observe_memory, daemon=True)
                            try:
                                monitor_thread.start()
                            except RuntimeError as error:
                                LOGGER.warning("candidate memory sampler unavailable for %s: %s", node_id, error)
                                monitor_thread = None

                        try:
                            result = run_candidate(
                                policy,
                                node_id,
                                source,
                                timeout_seconds=timeout,
                                cancel_requested=lambda: bool(select.select([connection], [], [], 0)[0]),
                                candidate_env=candidate_env,
                                on_output=forward_output if stream else None,
                                **({"on_started": forward_started}
                                   if start_events or memory_evidence is not None else {}),
                            )
                        finally:
                            monitor_stop.set()
                            if monitor_thread is not None:
                                monitor_thread.join(timeout=4)
                            if memory_evidence is not None:
                                try:
                                    if monitor_thread is not None and monitor_thread.is_alive():
                                        raise ValueError("candidate memory sampler did not stop")
                                    if sha256(source.read_bytes()).hexdigest() != original_source_sha:
                                        raise ValueError("candidate source changed during execution")
                                    memory_evidence.write_once(evidence_dir / f"{node_id}.json")
                                except (OSError, ValueError) as error:
                                    LOGGER.warning("candidate memory receipt unavailable for %s: %s", node_id, error)
                        if result.exit_code == 0:
                            workspace = source.parent
                            submission = workspace / "submission"
                            if submission.exists() or submission.is_symlink():
                                CandidateWorkspaceAccess(
                                    workspace=workspace,
                                    source=source,
                                    candidate_user="1001",
                                ).restore_submission(node_id)
                    finally:
                        with active_lock:
                            active_nodes.discard(node_id)
                finally:
                    if memory_held:
                        memory_gate.release()
                    if slot_held:
                        slots.release()
                    with admission:
                        admission.notify_all()
                reply = {
                    "exit_code": result.exit_code,
                    "stdout": result.stdout,
                    "stderr": result.stderr,
                    "timed_out": result.timed_out,
                    "cancelled": result.cancelled,
                    "output_limited": result.output_limited,
                    "elapsed_seconds": result.elapsed_seconds,
                }
                if stream:
                    reply["event"] = "result"
            except (OSError, ValueError, TypeError, json.JSONDecodeError, RuntimeError) as error:
                reply = {"error": type(error).__name__}
            try:
                connection.sendall(json.dumps(reply).encode("utf-8") + b"\n")
            except OSError:
                pass  # the runner already stopped an active container on disconnect

    class Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
        daemon_threads = False
        block_on_close = True

        def shutdown(self) -> None:
            stopping.set()
            super().shutdown()

        def server_close(self) -> None:
            super().server_close()
            try:
                current = address.lstat()
            except FileNotFoundError:
                return
            if stat.S_ISSOCK(current.st_mode) and current.st_ino == self.bound_inode:
                address.unlink()

    server = Server(str(address), Handler)
    os.chmod(address, 0o600)
    server.bound_inode = address.stat().st_ino
    return server


def request_loader_probe(address: Path, script: str, source_sha256: str) -> dict:
    """Ask the trusted host runner for one bounded CPU loader-length receipt."""
    relative = Path(script)
    if (not isinstance(script, str) or relative.is_absolute() or not relative.parts
            or ".." in relative.parts or not re.fullmatch(r"[0-9a-f]{64}", source_sha256)):
        raise ValueError("invalid source-bound loader probe request")
    request = json.dumps({"action": "probe_loader", "script": script,
                          "source_sha256": source_sha256}).encode() + b"\n"
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(110)
        connection.connect(str(address))
        connection.sendall(request)
        with connection.makefile("rb") as reader:
            response = reader.readline(4097)
    if not response or len(response) > 4096 or not response.endswith(b"\n"):
        raise RuntimeError("loader probe returned no bounded response")
    payload = json.loads(response)
    if (not isinstance(payload, dict) or payload.get("event") != "loader_probe"
            or not isinstance(payload.get("evidence"), dict)
            or payload["evidence"].get("schema") != "v511_cpu_loader_length_v1"
            or payload["evidence"].get("source_sha256") != source_sha256
            or type(payload["evidence"].get("steps_per_epoch")) is not int
            or not 1 <= payload["evidence"]["steps_per_epoch"] <= 100000):
        raise RuntimeError("loader probe did not return matching evidence")
    return payload["evidence"]


def submit_candidate(
    address: Path,
    node_id: str,
    script: str,
    *,
    timeout_seconds: float,
    queue_wait_seconds: float = 0.0,
    max_response_bytes: int = 64 * 1024 * 1024,
    candidate_env: dict[str, str] | None = None,
    on_output: Callable[[str, bytes], None] | None = None,
    on_started: Callable[[int], None] | None = None,
    cancel_requested: Callable[[], bool] | None = None,
) -> CandidateResult:
    """Call the fixed host runner without granting Docker access to the caller."""
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("candidate timeout must be positive and finite")
    if not math.isfinite(queue_wait_seconds) or queue_wait_seconds < 0:
        raise ValueError("candidate queue wait must be nonnegative and finite")
    if type(max_response_bytes) is not int or max_response_bytes <= 0:
        raise ValueError("candidate response limit must be a positive integer")
    request_payload = {
        "node_id": node_id,
        "script": script,
        "timeout_seconds": timeout_seconds,
    }
    if candidate_env is not None:
        request_payload["candidate_env"] = validated_candidate_env(candidate_env)
    if on_output is not None or on_started is not None:
        request_payload["stream"] = True
    if on_started is not None:
        request_payload["start_events"] = True
    request = json.dumps(request_payload).encode("utf-8") + b"\n"
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        # The runner starts the execution timeout only after admission. A
        # client may wait behind other GPU candidates before that point.
        connection.settimeout(queue_wait_seconds + timeout_seconds + 60)
        connection.connect(str(address))
        connection.sendall(request)
        finished = Event()
        watcher = None
        if cancel_requested is not None:
            def forward_cancellation() -> None:
                while not finished.wait(0.05):
                    try:
                        requested = cancel_requested()
                    except Exception:
                        requested = True  # A broken control channel must not keep training.
                    if requested:
                        try:
                            connection.sendall(b"\x00")
                        except OSError:
                            pass
                        return

            watcher = Thread(target=forward_cancellation, daemon=True)
            watcher.start()
        try:
            if on_output is None and on_started is None:
                response = bytearray()
                while len(response) <= max_response_bytes:
                    part = connection.recv(min(65536, max_response_bytes + 1 - len(response)))
                    if not part:
                        raise RuntimeError("candidate runner closed before responding")
                    response.extend(part)
                    if b"\n" in part:
                        break
                if len(response) > max_response_bytes:
                    raise RuntimeError("candidate runner response exceeded limit")
                payload = json.loads(response.split(b"\n", 1)[0])
            else:
                consumed = 0
                received_start = False
                with connection.makefile("rb") as reader:
                    while True:
                        frame = reader.readline(max_response_bytes - consumed + 1)
                        consumed += len(frame)
                        if not frame:
                            raise RuntimeError("candidate runner closed before responding")
                        if consumed > max_response_bytes or not frame.endswith(b"\n"):
                            raise RuntimeError("candidate runner response exceeded limit")
                        payload = json.loads(frame)
                        if not isinstance(payload, dict):
                            raise RuntimeError("candidate runner returned an invalid event")
                        if payload.get("event") == "output":
                            if set(payload) != {"event", "stream", "data"} or payload["stream"] not in {"stdout", "stderr"}:
                                raise RuntimeError("candidate runner returned an invalid output event")
                            try:
                                data = base64.b64decode(payload["data"], validate=True)
                            except (ValueError, TypeError) as exc:
                                raise RuntimeError("candidate runner returned invalid output data") from exc
                            if on_output is not None:
                                on_output(payload["stream"], data)
                            continue
                        if payload.get("event") == "started":
                            if (on_started is None or received_start or set(payload) != {"event", "pid"}
                                    or type(payload["pid"]) is not int or payload["pid"] <= 0):
                                raise RuntimeError("candidate runner returned an invalid start event")
                            on_started(payload["pid"])
                            received_start = True
                            continue
                        if payload.get("event") == "result":
                            payload = {key: value for key, value in payload.items() if key != "event"}
                        break
        finally:
            finished.set()
            if watcher is not None:
                watcher.join(timeout=1)
    if not isinstance(payload, dict):
        raise RuntimeError("candidate runner returned an invalid response")
    if "error" in payload:
        raise RuntimeError(f"candidate runner rejected request: {payload['error']}")
    expected = {
        "exit_code", "stdout", "stderr", "timed_out", "cancelled",
        "output_limited", "elapsed_seconds",
    }
    if set(payload) != expected or not (
        type(payload["exit_code"]) is int
        and isinstance(payload["stdout"], str)
        and isinstance(payload["stderr"], str)
        and type(payload["timed_out"]) is bool
        and type(payload["cancelled"]) is bool
        and type(payload["output_limited"]) is bool
        and type(payload["elapsed_seconds"]) in (int, float)
        and math.isfinite(payload["elapsed_seconds"])
        and payload["elapsed_seconds"] >= 0
    ):
        raise RuntimeError("candidate runner returned an invalid result")
    return CandidateResult(**payload)


def main(argv: list[str] | None = None) -> int:
    """Start the trusted host runner with policy fixed before controllers connect."""
    parser = argparse.ArgumentParser(description="Private bounded-concurrency Docker runner")
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--model-cache-root", type=Path, required=True)
    parser.add_argument("--dependency-overlay", type=Path)
    parser.add_argument("--gpu-device", required=True)
    parser.add_argument("--memory-limit", required=True)
    parser.add_argument("--max-timeout-seconds", type=float, required=True)
    parser.add_argument("--max-parallel-run", type=int, default=3)
    parser.add_argument("--memory-budget-mb", type=float)
    parser.add_argument("--fallback-peak-mb", type=float)
    parser.add_argument("--v511-training-receipts", action="store_true")
    args = parser.parse_args(argv)
    policy = CandidateContainerPolicy(
        image=args.image,
        project_root=args.project_root,
        run_root=args.run_root,
        dataset_root=args.dataset_root,
        dataset_name=args.dataset_name,
        gpu_device=args.gpu_device,
        memory_limit=args.memory_limit,
        model_cache_root=args.model_cache_root,
        dependency_overlay=args.dependency_overlay,
        enable_v511_training_receipts=args.v511_training_receipts,
    )
    with create_candidate_server(
        args.socket, policy, max_timeout_seconds=args.max_timeout_seconds,
        max_parallel_run=args.max_parallel_run,
        memory_budget_mb=args.memory_budget_mb,
        fallback_peak_mb=args.fallback_peak_mb,
    ) as server:
        stopping = False

        def stop_after_active_candidate(_signum: int, _frame: object) -> None:
            nonlocal stopping
            if not stopping:
                stopping = True
                Thread(target=server.shutdown, daemon=True).start()

        previous_term_handler = signal.signal(signal.SIGTERM, stop_after_active_candidate)
        try:
            server.serve_forever(poll_interval=0.2)
        except KeyboardInterrupt:
            pass
        finally:
            signal.signal(signal.SIGTERM, previous_term_handler)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
