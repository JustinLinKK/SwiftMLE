"""Fail-closed host gate for the next UW-Madison A10G campaign launch.

Call immediately before any prelaunch smoke or service creation. This module
observes the host only; it never stops a process or starts an experiment.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess


PROJECT = Path("/mnt/lightning-agent")
RUN_STORAGE = PROJECT / ".cache/freesound-extracted/.lightning-run-storage"
IMAGE = "sha256:b41594bf7f7a4c5e6eec896728e2353efaced9d8f831b018294e0dfaff146f51"
MIN_ROOT_FREE = 10_000_000_000
MIN_RUN_FREE = 25_000_000_000
MIN_RAM_AVAILABLE = 10_000_000_000


def _output(*args: str) -> str:
    return subprocess.check_output(args, text=True, timeout=20)


def collect() -> dict:
    """Collect fresh handles and resources, never a lock-file snapshot."""
    if RUN_STORAGE.is_symlink() or not RUN_STORAGE.is_dir():
        raise RuntimeError("run storage is unavailable or linked")
    memory = [line.split() for line in Path("/proc/meminfo").read_text().splitlines()
              if line.startswith("MemAvailable:")]
    if len(memory) != 1 or len(memory[0]) != 3 or memory[0][2] != "kB":
        raise RuntimeError("available host memory is unknown")
    gpu_lines = _output(
        "nvidia-smi", "--query-gpu=name,memory.total,memory.free,compute_mode",
        "--format=csv,noheader,nounits",
    ).splitlines()
    if len(gpu_lines) != 1 or len(gpu_lines[0].split(",")) != 4:
        raise RuntimeError("expected exactly one readable GPU")
    gpu = [field.strip() for field in gpu_lines[0].split(",")]
    return {
        "containers": _output("docker", "ps", "--format", "{{.Names}}").splitlines(),
        "gpu_processes": _output(
            "nvidia-smi", "--query-compute-apps=pid,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ).splitlines(),
        "processes": _output("ps", "-eo", "pid=,args=").splitlines(),
        "gpu": gpu,
        "root_free": int(_output("df", "--output=avail", "-B1", "/").splitlines()[-1]),
        "run_free": int(_output("df", "--output=avail", "-B1", str(RUN_STORAGE)).splitlines()[-1]),
        "ram_available": int(memory[0][1]) * 1024,
        "image_id": _output("docker", "image", "inspect", IMAGE,
                            "--format", "{{.Id}}").strip(),
    }


def verify(host: str, state: dict, *, memory_budget_mb: int) -> dict:
    """Reject overlapping work or a resource budget that the GPU cannot fit."""
    if host not in {"AWS-A10G-1", "AWS-A10G-2"}:
        raise ValueError("unknown campaign host")
    if type(memory_budget_mb) is not int or not 0 < memory_budget_mb <= 23000:
        raise ValueError("invalid explicit GPU memory budget")
    gpu = state.get("gpu")
    if (not isinstance(gpu, list) or len(gpu) != 4 or "A10G" not in gpu[0]
            or gpu[3].lower() != "default"):
        raise RuntimeError("host GPU is not an A10G in default compute mode")
    try:
        total_mb, free_mb = int(gpu[1]), int(gpu[2])
    except (ValueError, TypeError) as error:
        raise RuntimeError("GPU memory availability is unknown") from error
    names = state.get("containers")
    if not isinstance(names, list) or any(not isinstance(name, str) for name in names):
        raise RuntimeError("container inventory is invalid")
    if any(name.startswith("lightning-") and not any(
           role in name for role in ("format", "relay"))
           for name in names):
        raise RuntimeError("campaign controller or candidate is still live")
    gpu_processes = state.get("gpu_processes")
    if not isinstance(gpu_processes, list) or gpu_processes:
        raise RuntimeError("GPU compute process is still live")
    if total_mb < 22000 or free_mb < memory_budget_mb:
        raise RuntimeError("insufficient verified A10G GPU memory")
    if state.get("image_id") != IMAGE:
        raise RuntimeError("pinned candidate image is unavailable")
    for name, minimum in (("root_free", MIN_ROOT_FREE), ("run_free", MIN_RUN_FREE),
                          ("ram_available", MIN_RAM_AVAILABLE)):
        value = state.get(name)
        if type(value) is not int or value < minimum:
            raise RuntimeError(f"insufficient {name} for UW launch")
    processes = state.get("processes")
    if not isinstance(processes, list) or any(not isinstance(item, str) for item in processes):
        raise RuntimeError("process inventory is invalid")
    markers = ("candidate_runner_service.py", "Preflight_checker.staged_service serve",
               "localml_scheduler.execution.worker_entry", "rsync --server", "rclone ")
    own = str(os.getpid())
    if any(line.split(maxsplit=1)[0:1] != [own] and any(marker in line for marker in markers)
           for line in processes):
        raise RuntimeError("candidate worker, checker or transfer is still active")
    return {"host": host, "gpu": gpu[0], "gpu_free_mb": free_mb,
            "gpu_memory_budget_mb": memory_budget_mb,
            "root_free_bytes": state["root_free"],
            "run_free_bytes": state["run_free"],
            "ram_available_bytes": state["ram_available"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", choices=("AWS-A10G-1", "AWS-A10G-2"), required=True)
    parser.add_argument("--memory-budget-mb", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.host, collect(), memory_budget_mb=args.memory_budget_mb),
                     sort_keys=True))


if __name__ == "__main__":
    main()
