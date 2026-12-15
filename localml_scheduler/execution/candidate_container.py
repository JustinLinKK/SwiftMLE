"""Fixed Docker launch policy and bounded host runner for future candidates.

This module does not grant a controller access to Docker or replace either
agent's current executor.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math
import json
import os
from pathlib import Path
import re
import selectors
import shlex
import signal
import socket
import stat
import subprocess
import time
from typing import Mapping


_NODE_ID = re.compile(r"[0-9a-f]{32}\Z")
_IMAGE_DIGEST = re.compile(r"sha256:[0-9a-f]{64}\Z")
_DATASET_NAME = re.compile(r"[a-z0-9][a-z0-9-]*\Z")
_MEMORY_LIMIT = re.compile(r"[1-9][0-9]*[gGmM]\Z")
_CONTAINER_PROJECT = Path("/mnt/lightning-agent")
_STOP_VERIFICATION_GRACE_SECONDS = 35.0


def inspect_candidate_handle(policy, node_id: str) -> int:
    """Confirm a specific Docker container is running; this does not prove script execution."""
    if not isinstance(node_id, str) or not _NODE_ID.fullmatch(node_id):
        raise ValueError("invalid candidate node ID")
    name = f"lightning-candidate-{node_id}"
    result = subprocess.run([policy.docker_executable, "inspect", name],
                            capture_output=True, text=True, check=True, timeout=10)
    try:
        items = json.loads(result.stdout)
        if not isinstance(items, list) or len(items) != 1:
            raise ValueError("invalid container inspect response")
        item = items[0]
        labels = item["Config"]["Labels"]
        if (item["Name"] != f"/{name}" or item["Image"] != policy.image
                or labels.get("lightning.node_id") != node_id
                or labels.get("owner") != "downeyflyfan"):
            raise ValueError("candidate container identity mismatch")
        state = item["State"]
        if state["Running"] is not True or type(state["Pid"]) is not int or state["Pid"] <= 0:
            raise ValueError("candidate container is not running")
        return state["Pid"]
    except (KeyError, TypeError, json.JSONDecodeError) as error:
        raise ValueError("invalid container inspect response") from error


def inspect_candidate_process(policy, node_id: str, script: Path) -> int:
    """Verify a running container contains its expected Python/script process.

    A short-lived candidate may exit before inspection; absence is not proof it
    never ran. Caller must independently reconcile such cases.
    """
    inspect_candidate_handle(policy, node_id)
    expected = policy.docker_command(node_id, script)[-3:]
    name = f"lightning-candidate-{node_id}"
    result = subprocess.run([policy.docker_executable, "top", name, "-eo", "pid,args"],
                            capture_output=True, text=True, check=True, timeout=10)
    lines = result.stdout.splitlines()
    if not lines or lines[0].split()[:2] != ["PID", "COMMAND"]:
        raise ValueError("invalid container process response")
    matches = []
    for line in lines[1:]:
        try:
            fields = shlex.split(line)
        except ValueError:
            continue
        if len(fields) >= 4 and fields[0].isdecimal() and fields[1:4] == expected:
            matches.append(int(fields[0]))
    if len(matches) != 1 or matches[0] <= 0:
        raise ValueError("expected candidate process is not uniquely running")
    return matches[0]
_INTEGER_CANDIDATE_ENV = {
    "MLEVOLVE_JOB_SEED", "MLEVOLVE_BATCH_SIZE_OVERRIDE",
    "MLEVOLVE_GRADIENT_ACCUMULATION_OVERRIDE", "MLEVOLVE_WARMUP_STEPS_OVERRIDE",
    "MLEVOLVE_SCHEDULER_TOTAL_STEPS_OVERRIDE",
}
_FLOAT_CANDIDATE_ENV = {"MLEVOLVE_LEARNING_RATE_OVERRIDE"}


def build_isolation_probe_command(project: Path, image: str, loopback_port: int) -> list[str]:
    """Build a no-GPU candidate-identity probe against a live host-loopback listener."""
    project = Path(project)
    if not project.is_absolute() or not project.is_dir() or project.is_symlink():
        raise ValueError("probe project must be an existing absolute directory")
    if not _IMAGE_DIGEST.fullmatch(image) or type(loopback_port) is not int or not 1 <= loopback_port <= 65535:
        raise ValueError("probe image or port is invalid")
    script = '''import os, socket, struct
from pathlib import Path
assert (os.getuid(), os.getgid()) == (1001, 1000)
assert not os.path.exists('/var/run/docker.sock')
assert not any(k in os.environ for k in ('CODEX_RELAY_TOKEN', 'DEEPSEEK_API_KEY'))
paths = ('/home/downeyflyfan/.codex/auth.json', '/home/ec2-user/.codex/auth.json',
         '/root/.codex/auth.json', '/mnt/lightning-agent/.codex/auth.json',
         '/mnt/lightning-agent/.cache/codex-state/auth.json')
assert not any(os.access(p, os.R_OK) and Path(p).is_file() for p in paths)
routes = [row.split() for row in Path('/proc/net/route').read_text().splitlines()[1:]]
gateways = [socket.inet_ntoa(struct.pack('<I', int(r[2], 16))) for r in routes
            if len(r) > 2 and r[1] == '00000000' and r[2] != '00000000']
assert len(gateways) == 1, 'missing or ambiguous bridge gateway'
for address in ('127.0.0.1', gateways[0]):
    with socket.socket() as sock:
        sock.settimeout(1)
        assert sock.connect_ex((address, PORT)) != 0, 'host listener reachable'
print('CANDIDATE_ISOLATED')
'''.replace("PORT", str(loopback_port))
    return [
        "docker", "run", "--rm", "--network", "bridge", "--user", "1001:1000",
        "--memory", "256m", "--read-only", "--cap-drop=ALL", "--security-opt", "no-new-privileges",
        "--volume", f"{project}:/mnt/lightning-agent:ro", "--env", "NVIDIA_VISIBLE_DEVICES=void",
        "--entrypoint", "/usr/bin/python3", image, "-c", script,
    ]


def verify_bridge_isolation(project: Path, image: str, loopback_port: int) -> None:
    """Require an active loopback listener and a successful bridge candidate probe."""
    command = build_isolation_probe_command(project, image, loopback_port)
    try:
        with socket.create_connection(("127.0.0.1", loopback_port), timeout=2):
            pass
    except OSError as exc:
        raise RuntimeError("host loopback listener is not reachable") from exc
    result = subprocess.run(command, capture_output=True, text=True, timeout=30, check=False)
    if result.returncode != 0 or result.stdout.strip() != "CANDIDATE_ISOLATED":
        raise RuntimeError("candidate bridge isolation probe failed")


def validated_candidate_env(values: Mapping[str, str] | None) -> dict[str, str]:
    """Only bounded numeric training controls may cross the private runner socket."""
    if values is None:
        return {}
    if not isinstance(values, dict):
        raise ValueError("candidate environment must be a dictionary")
    result: dict[str, str] = {}
    for key, value in values.items():
        if type(key) is not str or type(value) is not str:
            raise ValueError("candidate environment entries must be strings")
        if key in _INTEGER_CANDIDATE_ENV:
            if not re.fullmatch(r"(?:0|[1-9][0-9]*)", value) or int(value) > 2**32 - 1:
                raise ValueError("candidate integer control is invalid")
            if key not in {"MLEVOLVE_JOB_SEED", "MLEVOLVE_WARMUP_STEPS_OVERRIDE"} and int(value) < 1:
                raise ValueError("candidate integer control must be positive")
        elif key in _FLOAT_CANDIDATE_ENV:
            try:
                parsed = float(value)
            except ValueError as exc:
                raise ValueError("candidate float control is invalid") from exc
            if not math.isfinite(parsed) or parsed <= 0:
                raise ValueError("candidate float control must be finite and positive")
        elif key == "CUBLAS_WORKSPACE_CONFIG":
            if value not in {":4096:8", ":16:8"}:
                raise ValueError("candidate CUDA workspace control is invalid")
        else:
            raise ValueError("candidate environment contains a forbidden key")
        result[key] = value
    return result


@dataclass(frozen=True)
class CandidateContainerPolicy:
    """Trusted mount and resource choices; a candidate may supply only its ID/script."""

    image: str
    project_root: Path
    run_root: Path
    dataset_root: Path
    dataset_name: str
    gpu_device: str
    memory_limit: str
    model_cache_root: Path
    dependency_overlay: Path | None = None
    docker_executable: str = "docker"
    enable_v511_training_receipts: bool = False

    def docker_command(
        self, node_id: str, script: Path, *, candidate_env: Mapping[str, str] | None = None,
    ) -> list[str]:
        """Return a constrained command for one existing script under the run root."""
        if not _NODE_ID.fullmatch(node_id):
            raise ValueError("unsafe candidate node ID")
        if not _IMAGE_DIGEST.fullmatch(self.image):
            raise ValueError("candidate image must be pinned by digest")
        if not _DATASET_NAME.fullmatch(self.dataset_name):
            raise ValueError("unsafe dataset name")
        if not self.gpu_device.isdecimal() or not _MEMORY_LIMIT.fullmatch(self.memory_limit):
            raise ValueError("invalid candidate resource limit")

        project = self.project_root.resolve(strict=True)
        run_root = self.run_root.resolve(strict=True)
        dataset = self.dataset_root.resolve(strict=True)
        model_cache = self.model_cache_root.resolve(strict=True)
        cache_parent = (project / ".cache" / "candidate_model_cache").resolve(strict=True)
        if (self.model_cache_root.is_symlink() or model_cache.parent != cache_parent
                or not model_cache.is_relative_to(project)
                or model_cache.is_relative_to(run_root)):
            raise ValueError("candidate model cache must be a separate run-scoped project cache")
        cache_stat = model_cache.stat()
        if (not model_cache.is_dir() or cache_stat.st_gid != 1000
                or stat.S_IMODE(cache_stat.st_mode) & 0o070 != 0o070):
            raise ValueError("candidate model cache is not accessible to group 1000")
        script_path = Path(script)
        if ".." in script_path.parts:
            raise ValueError("candidate script path must not traverse parent directories")
        try:
            run_relative = run_root.relative_to(project)
            script_relative = script_path.resolve(strict=True).relative_to(run_root)
        except ValueError as exc:
            raise ValueError("candidate script and run root must stay under the project") from exc
        if not run_root.is_dir() or not dataset.is_dir():
            raise ValueError("candidate run and dataset roots must be directories")
        if script_path.is_symlink() or any(
            (self.run_root / parent).is_symlink() for parent in script_relative.parents
        ):
            raise ValueError("candidate script path must not contain symlinks")
        if not script_path.is_file():
            raise ValueError("candidate script must be an existing regular file")
        if script_relative.parent == Path("."):
            raise ValueError("candidate working directory cannot be the run root")

        container_run_root = _CONTAINER_PROJECT / run_relative
        container_script = container_run_root / script_relative
        workspace = run_root / script_relative.parent
        workspace_stat = workspace.stat()
        if workspace_stat.st_gid != 1000 or stat.S_IMODE(workspace_stat.st_mode) & 0o030 != 0o030:
            raise ValueError("candidate working directory is not writable by group 1000")
        if stat.S_IMODE(workspace_stat.st_mode) & 0o040 != 0o040:
            raise ValueError("candidate working directory is not accessible by group 1000")
        pythonpath = str(_CONTAINER_PROJECT)
        if self.dependency_overlay is not None:
            overlay = self.dependency_overlay
            expected = project / ".cache" / "future_baseline_overlay"
            if (overlay != expected or overlay.is_symlink() or not overlay.is_dir()
                    or not overlay.resolve(strict=True).is_relative_to(project)):
                raise ValueError("dependency overlay must be the prepared project cache")
            overlay_stat = overlay.stat()
            if (overlay_stat.st_gid != 1000
                    or stat.S_IMODE(overlay_stat.st_mode) & 0o050 != 0o050):
                raise ValueError("dependency overlay is not accessible to group 1000")
            pythonpath = f"{_CONTAINER_PROJECT}/.cache/future_baseline_overlay:{pythonpath}"
        receipt_env: tuple[str, str, str] | None = None
        if self.enable_v511_training_receipts:
            from localml_scheduler.adapters.v511_fixed_training_plan import extract_fixed_training_plan

            evidence_root = project / "localml_scheduler" / "execution" / "v511_sitecustomize"
            sitecustomize = evidence_root / "sitecustomize.py"
            if (evidence_root.is_symlink() or sitecustomize.is_symlink()
                    or not sitecustomize.is_file()
                    or not evidence_root.resolve(strict=True).is_relative_to(project)):
                raise ValueError("trusted v5.1.1 measurement hook is unavailable")
            plan = extract_fixed_training_plan(script_path.read_text(encoding="utf-8"))
            if plan is not None:
                receipt = workspace / "working" / "v511_training_receipts.jsonl"
                # The isolated training hook creates "working" before its first
                # receipt. Reject an unsafe existing path, but allow that fresh
                # directory to be absent when the candidate is admitted.
                if (receipt.parent.is_symlink()
                        or (receipt.parent.exists() and not receipt.parent.is_dir())
                        or receipt.exists() or receipt.is_symlink()):
                    raise ValueError("v5.1.1 receipt output is unavailable or reused")
                receipt_env = (str(container_script), str(container_script.parent / "working" /
                                                         "v511_training_receipts.jsonl"),
                               plan.source_sha256)
                pythonpath = f"{_CONTAINER_PROJECT}/localml_scheduler/execution/v511_sitecustomize:{pythonpath}"
        command = [
            self.docker_executable, "run", "--rm", "--init",
            "--name", f"lightning-candidate-{node_id}",
            "--label", "owner=downeyflyfan",
            "--label", f"lightning.node_id={node_id}",
            "--network", "bridge",
            "--user", "1001:1000",
            "--gpus", f"device={self.gpu_device}",
            "--memory", self.memory_limit,
            "--shm-size", "1g",
            "--ulimit", "core=0:0",
            "--pids-limit", "128",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt", "no-new-privileges",
            "--volume", f"{project}:{_CONTAINER_PROJECT}:ro",
            "--volume", f"{run_root}:{container_run_root}:ro",
            "--volume", f"{workspace}:{container_script.parent}:rw",
            "--volume", f"{dataset}:/mnt/datasets/{self.dataset_name}:ro",
            "--volume", f"{model_cache}:/mnt/candidate-model-cache:rw",
            "--tmpfs", "/tmp:rw,nosuid,nodev,size=2g,uid=1001,gid=1000",
            "--env", "HOME=/tmp",
            "--env", "HF_HOME=/mnt/candidate-model-cache/hf",
            "--env", "XDG_CACHE_HOME=/mnt/candidate-model-cache/xdg",
            "--env", "TORCH_HOME=/mnt/candidate-model-cache/torch",
            "--env", "PYTHONDONTWRITEBYTECODE=1",
            "--env", f"PYTHONPATH={pythonpath}",
            "--workdir", str(container_script.parent),
        ]
        fixture = workspace / "fixture"
        if fixture.is_symlink():
            raise ValueError("candidate CPU fixture must not be a symlink")
        if fixture.exists():
            if not fixture.is_dir():
                raise ValueError("candidate CPU fixture is not a directory")
            # Keep the CPU check's two-example fixture out of the GPU candidate's
            # data lookup while retaining it for the concurrent checker service.
            command.extend(("--tmpfs", f"{container_script.parent}/fixture:rw,nosuid,nodev,size=1m,uid=1001,gid=1000"))
        for key, value in sorted(validated_candidate_env(candidate_env).items()):
            command.extend(("--env", f"{key}={value}"))
        if receipt_env is not None:
            command.extend(("--env", f"LIGHTNING_V511_EVIDENCE_SOURCE={receipt_env[0]}",
                            "--env", f"LIGHTNING_V511_EVIDENCE_RECEIPT={receipt_env[1]}",
                            "--env", f"LIGHTNING_V511_EVIDENCE_SHA256={receipt_env[2]}"))
        command.extend((
            self.image,
            "/mnt/lightning-agent/.venv/bin/python",
            "-u",
            str(container_script),
        ))
        return command


@dataclass(frozen=True)
class CandidateResult:
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool
    elapsed_seconds: float
    cancelled: bool = False
    output_limited: bool = False


def run_candidate(
    policy: CandidateContainerPolicy,
    node_id: str,
    script: Path,
    *,
    timeout_seconds: float,
    cancel_requested: Callable[[], bool] | None = None,
    max_output_bytes: int = 8 * 1024 * 1024,
    candidate_env: Mapping[str, str] | None = None,
    on_output: Callable[[str, bytes], None] | None = None,
    on_started: Callable[[int], None] | None = None,
) -> CandidateResult:
    """Run one candidate with bounded output and fail-closed stop conditions."""
    if timeout_seconds <= 0:
        raise ValueError("candidate timeout must be positive")
    if type(max_output_bytes) is not int or max_output_bytes <= 0:
        raise ValueError("candidate output limit must be a positive integer")
    command = policy.docker_command(node_id, script, candidate_env=candidate_env)
    environment = {
        key: value
        for key, value in os.environ.items()
        if key in {"PATH", "HOME", "LANG", "LC_ALL", "TERM"}
    }
    started = time.monotonic()
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=environment,
        start_new_session=True,
    )
    assert process.stdout is not None and process.stderr is not None
    captured = {"stdout": bytearray(), "stderr": bytearray()}
    total_output = 0
    reason = None
    failure: BaseException | None = None
    verified_started = False
    next_inspect = 0.0
    try:
        with selectors.DefaultSelector() as selector:
            for name, stream in (("stdout", process.stdout), ("stderr", process.stderr)):
                os.set_blocking(stream.fileno(), False)
                selector.register(stream, selectors.EVENT_READ, name)
            while True:
                now = time.monotonic()
                if on_started is not None and not verified_started and now >= next_inspect:
                    next_inspect = now + 0.5
                    try:
                        candidate_pid = inspect_candidate_process(policy, node_id, script)
                    except (ValueError, OSError, subprocess.SubprocessError):
                        pass  # Fast exit or transient inspection errors need later reconciliation.
                    else:
                        on_started(candidate_pid)
                        verified_started = True
                if process.poll() is not None and not selector.get_map():
                    break
                if cancel_requested is not None:
                    try:
                        if cancel_requested():
                            reason = "cancelled"
                            break
                    except Exception:
                        reason = "cancelled"
                        break
                remaining = timeout_seconds - (time.monotonic() - started)
                if remaining <= 0:
                    reason = "timed_out"
                    break
                for key, _ in selector.select(timeout=min(remaining, 0.2)):
                    stream = key.fileobj
                    data = os.read(stream.fileno(), 65536)
                    if not data:
                        selector.unregister(stream)
                        stream.close()
                        continue
                    available = max_output_bytes - total_output
                    captured[key.data].extend(data[:available])
                    total_output += min(len(data), available)
                    if on_output is not None and available > 0:
                        on_output(key.data, data[:available])
                    if len(data) > available:
                        reason = "output_limited"
                        break
                if reason is not None:
                    break
    except BaseException as error:
        failure = error
        reason = "failed"
    finally:
        process.stdout.close()
        process.stderr.close()
    stdout = captured["stdout"].decode("utf-8", errors="replace")
    stderr = captured["stderr"].decode("utf-8", errors="replace")
    if reason is None:
        return CandidateResult(process.returncode, stdout, stderr, False, time.monotonic() - started)
    name = f"lightning-candidate-{node_id}"
    stop_failed = False
    try:
        stop_proc = subprocess.run(
            [policy.docker_executable, "stop", "--time", "1", name],
            capture_output=True,
            text=True,
            timeout=10,
            env=environment,
            check=False,
        )
        stop_failed = stop_proc.returncode != 0
    except (OSError, subprocess.TimeoutExpired):
        stop_failed = True
    if stop_failed:
        try:
            subprocess.run(
                [policy.docker_executable, "kill", name],
                capture_output=True,
                text=True,
                timeout=10,
                env=environment,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            pass
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()
    stop_deadline = time.monotonic() + _STOP_VERIFICATION_GRACE_SECONDS
    forced_remove = False
    while True:
        status = subprocess.run(
            [
                policy.docker_executable, "ps",
                "--filter", f"name=^/{name}$",
                "--format", "{{.Names}}",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            env=environment,
            check=False,
        )
        if status.returncode != 0:
            raise RuntimeError("cannot verify stopped candidate container state")
        if name not in status.stdout.splitlines():
            break
        if not forced_remove:
            forced_remove = True
            for action in ("kill", "rm"):
                cmd = (
                    [policy.docker_executable, "kill", name]
                    if action == "kill"
                    else [policy.docker_executable, "rm", "-f", name]
                )
                try:
                    subprocess.run(
                        cmd,
                        capture_output=True,
                        text=True,
                        timeout=10,
                        env=environment,
                        check=False,
                    )
                except (OSError, subprocess.TimeoutExpired):
                    pass
        remaining = stop_deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError("stopped candidate container is still running")
        time.sleep(min(0.2, remaining))
    if failure is not None:
        raise failure
    return CandidateResult(
        {"cancelled": 130, "timed_out": 124, "output_limited": 125}[reason],
        stdout,
        stderr,
        reason == "timed_out",
        time.monotonic() - started,
        cancelled=reason == "cancelled",
        output_limited=reason == "output_limited",
    )
