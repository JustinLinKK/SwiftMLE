"""Bounded Docker preparation of a queued candidate's real loader length."""

from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import stat
import subprocess
from uuid import uuid4

from .v511_loader_contract import extract_loader_contract
from hashlib import sha256


class LoaderProbeError(ValueError):
    """The queued loader has no safe source-bound length evidence."""


def _prepare_working_mountpoint(source: Path, project_root: Path) -> None:
    """Provide the mountpoint before Docker binds the source directory read-only."""
    source = Path(source).resolve(strict=True)
    project_root = Path(project_root).resolve(strict=True)
    if not source.is_relative_to(project_root):
        raise LoaderProbeError("loader source is outside the mounted project")
    working = source.parent / "working"
    try:
        existing = working.lstat()
    except FileNotFoundError:
        try:
            working.mkdir(mode=0o2770)
            working.chmod(0o2770)
        except OSError as exc:
            raise LoaderProbeError("cannot prepare private loader mountpoint") from exc
        existing = working.lstat()
    if (not stat.S_ISDIR(existing.st_mode)
            or existing.st_gid != source.parent.stat().st_gid
            or not stat.S_IMODE(existing.st_mode) & 0o010):
        raise LoaderProbeError("loader mountpoint has an unsafe type or group")


def build_probe_command(*, source: Path, project_root: Path, public_data_root: Path,
                        image: str, container_name: str,
                        docker_executable: str = "docker") -> tuple[list[str], dict]:
    source = Path(source)
    if source.is_symlink() or not source.is_file() or source.stat().st_size > 1024 * 1024:
        raise LoaderProbeError("candidate source is not a small regular file")
    source = source.resolve(strict=True)
    project_root = Path(project_root).resolve(strict=True)
    public_data_root = Path(public_data_root).resolve(strict=True)
    if (not (project_root / "localml_scheduler" / "adapters" /
             "v511_loader_probe_worker.py").is_file()
            or not public_data_root.is_dir()
            or not image or not container_name.startswith("v511-loader-probe-")
            or not docker_executable or "/" in docker_executable):
        raise LoaderProbeError("incomplete isolated probe inputs")
    source_sha256 = sha256(source.read_bytes()).hexdigest()
    contract = extract_loader_contract(source.read_text(encoding="utf-8"))
    if contract is None or contract.source_sha256 != source_sha256:
        raise LoaderProbeError("queued source has no fixed loader contract")
    command = [
        docker_executable, "run", "--rm", "--pull", "never", "--name", container_name,
        "--label", "owner=downeyflyfan", "--label", "purpose=v511_loader_probe",
        "--network", "none", "--read-only", "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges", "--pids-limit", "64",
        "--memory", "2g", "--cpus", "1", "--user", "1001:1000",
        "--workdir", "/candidate",
        "--tmpfs", "/tmp:rw,nosuid,nodev,size=512m,mode=1777",
        "--tmpfs", "/candidate/working:rw,nosuid,nodev,noexec,size=64m,uid=1001,gid=1000,mode=700",
        "--mount", f"type=bind,src={source.parent},dst=/candidate,readonly",
        "--mount", f"type=bind,src={public_data_root},dst=/candidate/input,readonly",
        "--mount", (f"type=bind,src={project_root / 'localml_scheduler'},"
                    "dst=/scheduler/localml_scheduler,readonly"),
        "--mount", (f"type=bind,src={public_data_root},"
                    "dst=/work/datasets/petfinder-pawpularity-score/prepared/public,readonly"),
        "--env", "PYTHONPATH=/scheduler:/opt/ai-venv/lib/python3.14/site-packages",
        "--env", "CUDA_VISIBLE_DEVICES=-1", "--env", "NVIDIA_VISIBLE_DEVICES=void",
        "--env", "HF_HUB_OFFLINE=1", "--env", "TRANSFORMERS_OFFLINE=1",
        "--entrypoint", "/opt/ai-venv/bin/python", image,
        "-m", "localml_scheduler.adapters.v511_loader_probe_worker",
        "--source", f"/candidate/{source.name}", "--source-sha256", source_sha256,
    ]
    return command, {"source_sha256": source_sha256,
                     "loader_line": contract.loader_line,
                     "steps_line": contract.steps_line,
                     "adapter_method_line": contract.adapter_method_line}


def probe_loader_length(*, source: Path, project_root: Path, public_data_root: Path,
                        image: str, image_sha256: str, timeout_seconds: int = 90,
                        docker_executable: str = "docker") -> dict:
    """Run one no-GPU 2-GiB probe; return evidence or abstain.

    This is preparation outside the scheduler tick. A later runtime receipt
    must confirm the same source SHA and steps per epoch before rate learning.
    """
    if type(timeout_seconds) is not int or not 1 <= timeout_seconds <= 300:
        raise LoaderProbeError("probe deadline must be between 1 and 300 seconds")
    if not image_sha256.startswith("sha256:") or len(image_sha256) != 71:
        raise LoaderProbeError("pinned Docker image identity required")
    name = "v511-loader-probe-" + uuid4().hex
    command, expected = build_probe_command(
        source=source, project_root=project_root, public_data_root=public_data_root,
        image=image, container_name=name, docker_executable=docker_executable,
    )
    identity = subprocess.run([docker_executable, "image", "inspect", "-f", "{{.Id}}", image],
                              text=True, capture_output=True, timeout=10, check=False)
    if identity.returncode != 0 or identity.stdout.strip() != image_sha256:
        raise LoaderProbeError("pinned Docker image identity differs")
    _prepare_working_mountpoint(source, project_root)
    process = subprocess.Popen(command, text=True, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, start_new_session=True)
    try:
        stdout, _ = process.communicate(timeout=timeout_seconds)
    except subprocess.TimeoutExpired as exc:
        os.killpg(process.pid, signal.SIGKILL)
        process.communicate()
        subprocess.run([docker_executable, "rm", "-f", name], capture_output=True,
                       text=True, timeout=15, check=False)
        raise LoaderProbeError("isolated loader probe exceeded deadline") from exc
    if process.returncode != 0:
        raise LoaderProbeError(f"isolated loader probe exited {process.returncode}")
    try:
        evidence = json.loads(stdout.strip())
    except (ValueError, TypeError) as exc:
        raise LoaderProbeError("isolated loader probe returned no JSON evidence") from exc
    if (not isinstance(evidence, dict)
            or evidence.get("schema") != "v511_cpu_loader_length_v1"
            or any(evidence.get(key) != value for key, value in expected.items())
            or evidence.get("gpu_visible") is not False
            or type(evidence.get("steps_per_epoch")) is not int
            or not 1 <= evidence["steps_per_epoch"] <= 100000):
        raise LoaderProbeError("isolated loader evidence does not match source")
    return evidence
