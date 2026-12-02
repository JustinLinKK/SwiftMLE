"""Fresh UW A10G DeepSeek launches with only scheduler and predictor enabled."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import shlex
import shutil
import stat
import subprocess
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .a10g_uw_relay_smoke import load_scoped_relay_token, run_smoke


@dataclass(frozen=True)
class LaunchSpec:
    environment: dict[str, str]
    arguments: tuple[str, ...]


_RUN_ID = re.compile(
    r"uw_madison_a10g_(mlevolve|mlmaster)_deepseek_scheduler_predictor_[0-9]{8}_[0-9]{6}\Z"
)
_IMAGE = "sha256:b41594bf7f7a4c5e6eec896728e2353efaced9d8f831b018294e0dfaff146f51"
_TASK = "uw-madison-gi-tract-image-segmentation"
_STUDENT_SHA256 = "933802738f7236f64e1309414b7fac1f15d8983365c994d678740183314bf267"
_CONFIG_SHA256 = {
    "mlevolve": "91f96ea6e746af23f6ebfc0c37e690830d2f224a6b56881faeabe5c0369a76e2",
    "mlmaster": "fe7628f667d1d7dc4931e0369091c44d1f9cba143adba5858b8db0c68f1601be",
}
_CONFIG_RELATIVE_PATH = {
    "mlevolve": Path("Agent/MLEvolve/config/MLEvolve_config.yaml"),
    "mlmaster": Path("Agent/ML-Master/utils/ML-Master_config.yaml"),
}
_STUDENT_RELATIVE_PATH = Path(".cache/a10g_student_release/selected/S_A10G/student.ts")
_DISTRIBUTION_RELATIVE_PATH = Path(".cache/a10g_student_release/distribution")
_DISTRIBUTION_SHA256 = "dd1417806292b37d4382c3637ec59b393fa2d9140694dd742c9ab57d4237583f"
_REMOTE_ARTIFACT_HASHES = r'''
import hashlib
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
result = {}

def digest_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

for name in sys.argv[2:]:
    source = root / name
    if source.is_symlink():
        raise ValueError("release artifact contains a symlink")
    if source.is_dir():
        entries = sorted(source.rglob("*"))
        if any(path.is_symlink() for path in entries):
            raise ValueError("distribution contains a symlink")
        files = sorted(
            (path for path in entries if path.is_file()),
            key=lambda path: path.relative_to(source).as_posix(),
        )
        if not files:
            raise ValueError("distribution is empty")
        digest = hashlib.sha256()
        for path in files:
            digest.update(path.relative_to(source).as_posix().encode("utf-8") + b"\0")
            digest.update(bytes.fromhex(digest_file(path)))
            digest.update(b"\0")
        result[name] = digest.hexdigest()
    else:
        result[name] = digest_file(source)
print(json.dumps(result, sort_keys=True))
'''
_REMOTE_HOST_PROBE = r'''
import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

project = Path(sys.argv[1])

def output(argv):
    result = subprocess.run(argv, capture_output=True, text=True, timeout=10, check=False)
    if result.returncode != 0:
        raise RuntimeError("host observation failed")
    return result.stdout

transfer_pids = []
worker_pids = []
for entry in Path("/proc").iterdir():
    if not entry.name.isdigit() or int(entry.name) == os.getpid():
        continue
    try:
        tokens = [item.decode("utf-8", "replace") for item in
                  (entry / "cmdline").read_bytes().split(b"\0") if item]
    except (OSError, PermissionError):
        continue
    if not tokens:
        continue
    if Path(tokens[0]).name in {"rsync", "scp", "sftp", "rclone"}:
        transfer_pids.append(int(entry.name))
    if any(token.endswith(("Agent/MLEvolve/run.py", "Agent/ML-Master/main_mcts.py"))
           for token in tokens) or any(
        tokens[index:index + 2] == ["-m", "localml_scheduler.execution.candidate_runner_service"]
        for index in range(len(tokens) - 1)
    ):
        worker_pids.append(int(entry.name))

containers = output(["docker", "ps", "--format", "{{.Names}}"]).splitlines()
busy_containers = sorted(name for name in containers if not (
    name == "downeyflyfan-workspace"
    or name.startswith(("lightning-a1-", "lightning-a2-"))
    and ("-format-" in name or "-relay-" in name)
))
gpu_rows = output([
    "nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits",
]).splitlines()
gpu_pids = sorted(int(row.strip()) for row in gpu_rows if row.strip().isdigit())
meminfo = (Path("/proc/meminfo").read_text().splitlines())
mem_available_kib = next(int(line.split()[1]) for line in meminfo
                         if line.startswith("MemAvailable:"))
snapshot = {
    "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "transfer_pids": sorted(set(transfer_pids)),
    "worker_pids": sorted(set(worker_pids)),
    "gpu_pids": gpu_pids,
    "busy_containers": busy_containers,
    "disk_free_bytes": shutil.disk_usage(project / ".cache/freesound-extracted").free,
    "memory_available_bytes": mem_available_kib * 1024,
}
print(json.dumps(snapshot, sort_keys=True))
'''


def probe_host(host: str, project: Path) -> dict[str, object]:
    """Collect fresh process, container, GPU and capacity evidence via SSH."""
    if host not in {"AWS-A10G-1", "AWS-A10G-2"} or project != Path("/mnt/lightning-agent"):
        raise ValueError("unexpected AWS host or project path")
    remote = f"python3 -c {shlex.quote(_REMOTE_HOST_PROBE)} {shlex.quote(str(project))}"
    argv = [
        "ssh", "-o", "RemoteCommand=none", "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=8", host, remote,
    ]
    completed = subprocess.run(argv, capture_output=True, text=True, timeout=20, check=False)
    if completed.returncode != 0:
        raise RuntimeError("AWS host probe failed")
    try:
        snapshot = json.loads(completed.stdout)
    except (TypeError, json.JSONDecodeError) as exc:
        raise RuntimeError("AWS host probe returned invalid data") from exc
    if not isinstance(snapshot, dict):
        raise RuntimeError("AWS host probe returned invalid data")
    snapshot["observed_at_monotonic"] = time.monotonic()
    launch_blockers(snapshot)
    return snapshot


def launch_blockers(snapshot: dict[str, object]) -> tuple[str, ...]:
    """Fail closed on stale or incomplete live-host evidence before a new run."""
    required = {
        "utc", "observed_at_monotonic", "transfer_pids", "worker_pids",
        "gpu_pids", "busy_containers", "disk_free_bytes", "memory_available_bytes",
    }
    if required - snapshot.keys():
        raise ValueError("incomplete AWS host observation")
    age = time.monotonic() - float(snapshot["observed_at_monotonic"])
    if age < -1 or age > 10:
        raise ValueError("stale AWS host observation")
    blockers: list[str] = []
    if snapshot["transfer_pids"]:
        blockers.append("live transfer")
    if snapshot["worker_pids"]:
        blockers.append("live controller or candidate worker")
    if snapshot["gpu_pids"]:
        blockers.append("GPU compute process")
    if snapshot["busy_containers"]:
        blockers.append("active non-service container")
    if int(snapshot["disk_free_bytes"]) < 20 * 1024**3:
        blockers.append("insufficient experiment-volume disk")
    if int(snapshot["memory_available_bytes"]) < 12 * 1024**3:
        blockers.append("insufficient host memory")
    return tuple(blockers)


def _sha256_tree(root: Path) -> str:
    """Hash the exact relative names and bytes of an immutable release tree."""
    if root.is_symlink():
        raise ValueError("distribution contains a symlink")
    if not root.is_dir():
        raise FileNotFoundError(root)
    entries = sorted(root.rglob("*"))
    if any(path.is_symlink() for path in entries):
        raise ValueError("distribution contains a symlink")
    files = sorted(
        (path for path in entries if path.is_file()),
        key=lambda path: path.relative_to(root).as_posix(),
    )
    if not files:
        raise ValueError("distribution is empty")
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0")
        with path.open("rb") as stream:
            digest.update(bytes.fromhex(hashlib.file_digest(stream, "sha256").hexdigest()))
        digest.update(b"\0")
    return digest.hexdigest()


def verify_launch_artifacts(project: Path, *, agent: str) -> dict[str, str]:
    """Fail closed unless the agent YAML and complete student runtime are pinned."""
    if agent not in _CONFIG_RELATIVE_PATH:
        raise ValueError("unknown ablation agent")
    expected = {
        _CONFIG_RELATIVE_PATH[agent]: _CONFIG_SHA256[agent],
        _STUDENT_RELATIVE_PATH: _STUDENT_SHA256,
    }
    actual: dict[str, str] = {}
    for relative, pinned_sha256 in expected.items():
        source = project / relative
        with source.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != pinned_sha256:
            kind = "student" if relative == _STUDENT_RELATIVE_PATH else "agent config"
            raise ValueError(f"{kind} SHA256 does not match the pinned baseline artifact")
        actual[str(relative)] = digest
    distribution_digest = _sha256_tree(project / _DISTRIBUTION_RELATIVE_PATH)
    if distribution_digest != _DISTRIBUTION_SHA256:
        raise ValueError("distribution SHA256 does not match the pinned runtime artifact")
    actual[str(_DISTRIBUTION_RELATIVE_PATH)] = distribution_digest
    return actual


def verify_remote_launch_artifacts(host: str, project: Path, *, agent: str) -> dict[str, str]:
    """Independently hash the AWS copies before using them in a new controller."""
    if host not in {"AWS-A10G-1", "AWS-A10G-2"} or project != Path("/mnt/lightning-agent"):
        raise ValueError("unexpected AWS host or project path")
    if agent not in _CONFIG_RELATIVE_PATH:
        raise ValueError("unknown ablation agent")
    expected = {
        str(_CONFIG_RELATIVE_PATH[agent]): _CONFIG_SHA256[agent],
        str(_STUDENT_RELATIVE_PATH): _STUDENT_SHA256,
        str(_DISTRIBUTION_RELATIVE_PATH): _DISTRIBUTION_SHA256,
    }
    remote = " ".join((
        "python3", "-c", shlex.quote(_REMOTE_ARTIFACT_HASHES),
        shlex.quote(str(project)),
        *(shlex.quote(name) for name in expected),
    ))
    completed = subprocess.run(
        ["ssh", "-o", "RemoteCommand=none", "-o", "BatchMode=yes",
         "-o", "ConnectTimeout=8", host, remote],
        capture_output=True, text=True, timeout=35, check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError("AWS artifact hash probe failed")
    try:
        observed = json.loads(completed.stdout)
    except (TypeError, json.JSONDecodeError) as exc:
        raise RuntimeError("AWS artifact hash probe returned invalid data") from exc
    if not isinstance(observed, dict) or set(observed) != set(expected):
        raise RuntimeError("AWS artifact hash probe returned incomplete data")
    for name, pinned_sha256 in expected.items():
        if observed[name] != pinned_sha256:
            if name == str(_STUDENT_RELATIVE_PATH):
                kind = "student"
            elif name == str(_DISTRIBUTION_RELATIVE_PATH):
                kind = "distribution"
            else:
                kind = "agent config"
            raise ValueError(f"remote {kind} SHA256 does not match the pinned baseline artifact")
    return observed


def build_launch(
    project: Path, run_id: str, *, agent: str,
    experimental_risk_mb: int | None = None,
) -> LaunchSpec:
    """Describe one ablation without changing a supplied agent configuration."""
    if not project.is_absolute() or len(project.parts) < 3:
        raise ValueError("project must be a narrow absolute path")
    match = _RUN_ID.fullmatch(run_id)
    if match is None or match.group(1) != agent:
        raise ValueError("run ID must match the selected agent and ablation")
    if experimental_risk_mb is not None and (
        type(experimental_risk_mb) is not int or not 4096 <= experimental_risk_mb <= 6000
    ):
        raise ValueError("experimental risk reservation must be 4096-6000 MiB")

    cache = project / ".cache"
    public = Path("/mnt/datasets/uw-madison-gi-tract-image-segmentation")
    run_root = cache / "freesound-extracted" / ".cache" / "experiment_runs" / "uw_scheduler_ablation" / run_id
    relay_port = 8001 if agent == "mlevolve" else 8002
    environment = {
        "LIGHTNING_PLUGINS": "scheduler,predictor",
        "LIGHTNING_A10G_STUDENT_ADVISORY": "1",
        "LIGHTNING_DECOUPLED_SUPPLY": "1",
        "LIGHTNING_SCHEDULER_DECISION_MODE": "backend_awared",
        "LIGHTNING_PREFLIGHT_SPECULATIVE": "0",
        "LIGHTNING_PREFLIGHT_GUIDANCE_ONLY": "0",
        "LIGHTNING_PREFLIGHT_REQUIRE_STAGED_MANIFEST": "0",
        "LIGHTNING_PREFLIGHT_STAGED_IMAGE": "",
        "LIGHTNING_PERFSEER_CALIBRATION_PATH": "",
        "LIGHTNING_PERFSEER_PEAK_CALIBRATION_PATH": "",
        "LIGHTNING_CANDIDATE_RUNNER_SOCKET": "/run/runner/runner.sock",
        "LIGHTNING_CANDIDATE_RUN_ROOT": str(run_root),
        "CUDA_VISIBLE_DEVICES": "0",
        "GRADING_SERVER_PORT": "5006",
        "PYTHONUNBUFFERED": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "HOME": str(run_root / "home"),
        "TORCH_HOME": str(run_root / "torch"),
        "XDG_CACHE_HOME": str(run_root / "xdg"),
        "HF_HOME": str(run_root / "hf"),
        "PYTHONPATH": str(project / ("Agent/MLEvolve" if agent == "mlevolve" else "Agent/ML-Master")) + ":" + str(project),
    }
    if experimental_risk_mb is not None:
        environment["LIGHTNING_UW_OPAQUE_VRAM_RISK_MB"] = str(experimental_risk_mb)
    if agent == "mlevolve":
        environment.update({
            "LIGHTNING_SCHEDULER_PACKING_BACKEND": "cuda_process",
            "MLEVOLVE_CONFIG_FILE": str(project / "Agent/MLEvolve/config/MLEvolve_config.yaml"),
            "MLEVOLVE_BASELINE_EVENTS_FILE": str(run_root / "events.jsonl"),
        })
    else:
        environment.update({
            "MLMASTER_CONFIG_FILE": str(project / "Agent/ML-Master/utils/ML-Master_config.yaml"),
            "MLMASTER_BASELINE_EVENTS_FILE": str(run_root / "events.jsonl"),
            "MLMASTER_SERIAL_GPU_EXECUTION": "0",
        })
    description = (
        project / "Agent/ML-Master/dataset/full_instructions"
        / "uw-madison-gi-tract-image-segmentation/full_instructions.txt"
        if agent == "mlmaster"
        else public / "description.md"
    )
    log_dir = run_root if agent == "mlevolve" else run_root / "logs"
    workspace_dir = run_root if agent == "mlevolve" else run_root / "workspaces"
    arguments = (
        f"data_dir={public}",
        "dataset_dir=/mnt/datasets",
        f"desc_file={description}",
        f"log_dir={log_dir}",
        f"workspace_dir={workspace_dir}",
        f"exp_name={run_id}",
        "agent.code.model=deepseek-flash",
        "agent.feedback.model=deepseek-flash",
        f"agent.code.base_url=http://127.0.0.1:{relay_port}/v1",
        f"agent.feedback.base_url=http://127.0.0.1:{relay_port}/v1",
        "start_cpu_id=0",
        "cpu_number=4",
    )
    if agent == "mlevolve":
        arguments += (
            "exp_id=uw-madison-gi-tract-image-segmentation",
            f"torch_hub_dir={run_root / 'torch/hub'}",
            f"agent.memory_embedding_model_path={cache / 'models/bge-base-en-v1.5'}",
        )
    else:
        relay_token = "${oc.env:MLMASTER_LOCAL_RELAY_TOKEN}"
        arguments += (
            f"agent.code.api_key={relay_token}",
            f"agent.feedback.api_key={relay_token}",
        )
    return LaunchSpec(environment=environment, arguments=arguments)


def build_runtime_commands(
    project: Path, run_id: str, *, agent: str, runner_dir: Path,
    experimental_risk_mb: int | None = None,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Render the isolated baseline-equivalent runner and Docker controller commands."""
    launch = build_launch(project, run_id, agent=agent, experimental_risk_mb=experimental_risk_mb)
    if not runner_dir.is_absolute() or runner_dir.parent != Path("/tmp"):
        raise ValueError("runner directory must be a narrow /tmp child")
    run_root = Path(launch.environment["LIGHTNING_CANDIDATE_RUN_ROOT"])
    public = project / ".cache/uw-madison-offline/prepared/public"
    python = str(project / ".venv/bin/python")
    runner = (
        python, "-m", "localml_scheduler.execution.candidate_runner_service",
        "--socket", str(runner_dir / "runner.sock"),
        "--image", _IMAGE,
        "--project-root", str(project),
        "--run-root", str(run_root),
        "--dataset-root", str(public),
        "--dataset-name", _TASK,
        "--model-cache-root", str(project / ".cache/candidate_model_cache" / run_id),
        "--dependency-overlay", str(project / ".cache/future_baseline_overlay"),
        "--gpu-device", "0",
        "--memory-limit", "3g",
        "--max-timeout-seconds", "600",
        "--max-parallel-run", "3",
    )
    source = project / ("Agent/MLEvolve/run.py" if agent == "mlevolve" else "Agent/ML-Master/main_mcts.py")
    workdir = source.parent
    name = f"lightning-{agent}-uw-scheduler-predictor-{run_id}"
    controller = (
        "docker", "run", "-d", "--name", name,
        "--label", "owner=yufanwang",
        "--label", f"lightning.agent={agent}",
        "--label", "lightning.method=SwiftMLE",
        "--label", "lightning.model=deepseek-flash",
        "--label", f"lightning.task={_TASK}",
        "--gpus", "device=0",
        "--network", "host",
        "--memory", "3g",
        "--shm-size", "512m",
        "--pids-limit", "512",
        "--read-only",
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        "--ulimit", "nofile=32768:65536",
        "--user", "1000:1000",
        "--workdir", str(workdir),
        "--tmpfs", "/tmp:rw,nosuid,nodev,size=1g,uid=1000,gid=1000",
        "--mount", f"type=bind,src={project},dst={project},readonly",
        "--mount", f"type=bind,src={public},dst=/mnt/datasets/{_TASK},readonly",
        "--mount", f"type=bind,src={runner_dir},dst=/run/runner,readonly",
        "--mount", f"type=bind,src={run_root},dst={run_root}",
        *(item for key in launch.environment for item in ("--env", key)),
        "--env", "DEEPSEEK_API_KEY" if agent == "mlevolve" else "MLMASTER_LOCAL_RELAY_TOKEN",
        "--entrypoint", python,
        _IMAGE,
        "-u", str(source),
        *launch.arguments,
    )
    return runner, controller


def _probe_host_local(project: Path) -> dict[str, object]:
    """Take the same process/GPU/capacity snapshot on the AWS host itself."""
    completed = subprocess.run(
        ["python3", "-c", _REMOTE_HOST_PROBE, str(project)],
        capture_output=True, text=True, timeout=20, check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError("local AWS host probe failed")
    try:
        snapshot = json.loads(completed.stdout)
    except (TypeError, json.JSONDecodeError) as exc:
        raise RuntimeError("local AWS host probe returned invalid data") from exc
    if not isinstance(snapshot, dict):
        raise RuntimeError("local AWS host probe returned invalid data")
    snapshot["observed_at_monotonic"] = time.monotonic()
    return snapshot


def verify_format_contract(sample_submission: Path) -> None:
    """Prove the local format service accepts the public UW submission contract."""
    boundary = "lightning-uw-contract"
    sample = sample_submission.read_bytes()
    body = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="file"; filename="sample_submission.csv"\r\n'
        "Content-Type: text/csv\r\n\r\n"
    ).encode() + sample + f"\r\n--{boundary}--\r\n".encode()
    request = Request(
        "http://127.0.0.1:5006/validate", data=body,
        headers={
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "exp-id": _TASK,
        },
        method="POST",
    )
    try:
        with urlopen("http://127.0.0.1:5006/health", timeout=5) as response:
            if response.status != 200 or json.loads(response.read()).get("status") != "running":
                raise ValueError("format service is not running")
        with urlopen(request, timeout=10) as response:
            if response.status != 200 or json.loads(response.read()).get("is_valid") is not True:
                raise ValueError("sample submission was rejected")
    except (HTTPError, URLError, TimeoutError, OSError, ValueError, json.JSONDecodeError):
        raise RuntimeError("UW format validation failed") from None


def _launch_prepared_run(
    project: Path,
    run_root: Path,
    runner_dir: Path,
    controller_name: str,
    runner_command: tuple[str, ...],
    controller_command: tuple[str, ...],
    environment: dict[str, str],
) -> dict[str, str]:
    """Start the private runner before Docker, preserving any possibly live controller."""
    run_root.mkdir(mode=0o770, parents=True, exist_ok=False)
    for name in ("home", "torch", "xdg", "hf"):
        (run_root / name).mkdir(mode=0o770)
    model_cache = project / ".cache/candidate_model_cache" / run_root.name
    model_cache.mkdir(mode=0o775, parents=True, exist_ok=False)
    model_cache.chmod(0o775)
    runner_dir.mkdir(mode=0o700)
    runner_socket = runner_dir / "runner.sock"
    with (run_root / "runner.log").open("ab") as runner_log:
        runner = subprocess.Popen(
            runner_command, cwd=project, stdin=subprocess.DEVNULL,
            stdout=runner_log, stderr=subprocess.STDOUT, start_new_session=True,
        )
    controller_may_be_live = False
    try:
        for _ in range(100):
            if runner.poll() is not None:
                raise RuntimeError("candidate runner exited before opening its socket")
            try:
                mode = runner_socket.stat().st_mode
            except FileNotFoundError:
                time.sleep(0.1)
                continue
            if stat.S_ISSOCK(mode) and stat.S_IMODE(mode) == 0o600:
                break
            raise RuntimeError("candidate runner socket is not private")
        else:
            raise RuntimeError("candidate runner socket did not become ready")

        # Once Docker receives the request, a timeout or lost reply cannot
        # prove that no controller was created. Preserve its runner on error.
        controller_may_be_live = True
        started = subprocess.run(
            controller_command, env=environment, capture_output=True,
            text=True, timeout=45, check=False,
        )
        if started.returncode != 0:
            raise RuntimeError("Docker controller start failed")
        controller_id = started.stdout.strip()
        if not controller_id:
            raise RuntimeError("Docker controller did not return an identity")
        inspected = subprocess.run(
            ("docker", "inspect", controller_name),
            capture_output=True, text=True, timeout=10, check=False,
        )
        if inspected.returncode != 0:
            raise RuntimeError("Docker controller state could not be verified")
        try:
            payload = json.loads(inspected.stdout)
            if len(payload) != 1 or payload[0]["State"]["Running"] is not True:
                raise ValueError("controller is not running")
        except (TypeError, IndexError, KeyError, ValueError, json.JSONDecodeError):
            raise RuntimeError("Docker controller did not remain running") from None
        return {
            "run_root": str(run_root),
            "runner_pid": str(runner.pid),
            "controller_name": controller_name,
            "controller_id": controller_id,
        }
    except BaseException:
        if not controller_may_be_live and runner.poll() is None:
            runner.terminate()
        raise


def verify_controller_imports(project: Path, *, agent: str) -> None:
    """Import the selected controller and scheduler in its pinned, CPU-only image."""
    entry = {"mlevolve": "run", "mlmaster": "main_mcts"}.get(agent)
    if entry is None:
        raise ValueError("unknown ablation agent")
    agent_root = project / ("Agent/MLEvolve" if agent == "mlevolve" else "Agent/ML-Master")
    script = "\n".join((
        "import importlib",
        f'importlib.import_module("{entry}")',
        f'importlib.import_module("localml_scheduler.adapters.{agent}_supply")',
        'importlib.import_module("localml_scheduler.adapters.a10g_student_candidate")',
        'importlib.import_module("localml_scheduler.adapters.a10g_student_worker")',
        'importlib.import_module("localml_scheduler.adapters.mlevolve_runner")',
        'importlib.import_module("localml_scheduler.scheduler.candidate_supply")',
    ))
    command = (
        "docker", "run", "--rm", "--network", "none", "--read-only",
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--pids-limit", "256", "--memory", "3g", "--cpus", "2",
        "--user", "1000:1000", "--workdir", str(agent_root),
        "--tmpfs", "/tmp:rw,nosuid,nodev,size=512m,uid=1000,gid=1000",
        "--mount", f"type=bind,src={project},dst={project},readonly",
        "--env", f"PYTHONPATH={agent_root}:{project}",
        "--env", "CUDA_VISIBLE_DEVICES=-1",
        "--env", "NVIDIA_VISIBLE_DEVICES=void",
        "--env", "PYTHONDONTWRITEBYTECODE=1",
        "--env", "HOME=/tmp",
        "--entrypoint", str(project / ".venv/bin/python"),
        _IMAGE, "-c", script,
    )
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=120, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        raise RuntimeError("controller import smoke failed") from None
    if result.returncode != 0:
        raise RuntimeError("controller import smoke failed")


def verify_host_runtime(
    project: Path, agent: str, run_root: Path, controller_name: str
) -> None:
    """Check the exact data, Python and Docker prerequisites on the AWS host."""
    if (os.getuid(), os.getgid()) != (1000, 1000):
        raise RuntimeError("launch requires project-owner UID/GID 1000")
    public = project / ".cache/uw-madison-offline/prepared/public"
    required_dirs = [public, project / ".cache/future_baseline_overlay"]
    if agent == "mlevolve":
        required_dirs.append(project / ".cache/models/bge-base-en-v1.5")
    if not all(path.is_dir() for path in required_dirs):
        raise RuntimeError("public data, dependency overlay or model cache is missing")
    if not (project / ".venv/bin/python").is_file():
        raise RuntimeError("project Python environment is missing")
    if run_root.exists():
        raise RuntimeError("ablation run root already exists")
    cache_parent = project / ".cache/candidate_model_cache"
    if not cache_parent.is_dir() or shutil.disk_usage(cache_parent).free < 8 * 1024**3:
        raise RuntimeError("insufficient candidate-cache disk")
    if (cache_parent / run_root.name).exists():
        raise RuntimeError("candidate model cache already exists")
    image = subprocess.run(
        ("docker", "image", "inspect", _IMAGE),
        capture_output=True, text=True, timeout=10, check=False,
    )
    if image.returncode != 0:
        raise RuntimeError("pinned Docker image unavailable")
    containers = subprocess.run(
        ("docker", "ps", "-a", "--format", "{{.Names}}"),
        capture_output=True, text=True, timeout=10, check=False,
    )
    if containers.returncode != 0 or controller_name in containers.stdout.splitlines():
        raise RuntimeError("controller name unavailable")
    verify_controller_imports(project, agent=agent)


def start_host_run(
    project: Path, run_id: str, *, agent: str,
    experimental_risk_mb: int | None = None,
) -> dict[str, str]:
    """Start one host-side UW ablation only after fresh occupancy gates."""
    if project != Path("/mnt/lightning-agent"):
        raise ValueError("unexpected AWS project path")
    launch = build_launch(project, run_id, agent=agent, experimental_risk_mb=experimental_risk_mb)
    blockers = launch_blockers(_probe_host_local(project))
    if blockers:
        raise RuntimeError("AWS host is not launch-ready: " + ", ".join(blockers))
    verify_launch_artifacts(project, agent=agent)
    run_root = Path(launch.environment["LIGHTNING_CANDIDATE_RUN_ROOT"])
    runner_dir = Path("/tmp") / f"lw-{secrets.token_hex(8)}"
    runner_command, controller_command = build_runtime_commands(
        project, run_id, agent=agent, runner_dir=runner_dir,
        experimental_risk_mb=experimental_risk_mb,
    )
    controller_name = controller_command[controller_command.index("--name") + 1]
    verify_host_runtime(project, agent, run_root, controller_name)
    run_smoke(agent)
    verify_format_contract(
        project / ".cache/uw-madison-offline/prepared/public/sample_submission.csv"
    )
    token = load_scoped_relay_token(agent)
    blockers = launch_blockers(_probe_host_local(project))
    if blockers:
        raise RuntimeError("AWS host changed before launch: " + ", ".join(blockers))
    environment = os.environ.copy()
    environment.update(launch.environment)
    credential_name = "DEEPSEEK_API_KEY" if agent == "mlevolve" else "MLMASTER_LOCAL_RELAY_TOKEN"
    environment[credential_name] = token
    return _launch_prepared_run(
        project, run_root, runner_dir, controller_name,
        runner_command, controller_command, environment,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Start one verified AWS A10G UW ablation")
    parser.add_argument("--launch", action="store_true", help="actually start the guarded run")
    parser.add_argument("--experimental-risk-mb", type=int, default=None)
    parser.add_argument("agent", choices=("mlevolve", "mlmaster"))
    parser.add_argument("run_id")
    arguments = parser.parse_args(argv)
    if not arguments.launch:
        parser.error("--launch is required to start an AWS run")
    result = start_host_run(
        Path("/mnt/lightning-agent"), arguments.run_id, agent=arguments.agent,
        experimental_risk_mb=arguments.experimental_risk_mb,
    )
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
