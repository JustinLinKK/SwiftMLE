"""Fail closed before admitting a new run to a single-GPU container."""

from __future__ import annotations

import subprocess
import sys


def ensure_gpu_idle() -> None:
    """Reject a detached worker or any active GPU compute process."""
    processes = subprocess.run(
        ["ps", "-eo", "pid=,args="],
        capture_output=True,
        check=True,
        text=True,
        timeout=10,
    ).stdout
    if any(
        "localml_scheduler.execution.worker_entry" in line
        or "/instrumented_scripts/runfile_" in line
        for line in processes.splitlines()
    ):
        raise RuntimeError("An existing scheduler worker is still active")

    gpu_apps = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        capture_output=True,
        check=True,
        text=True,
        timeout=10,
    ).stdout
    if gpu_apps.strip():
        raise RuntimeError("The GPU still has an active compute process")


if __name__ == "__main__":
    try:
        ensure_gpu_idle()
    except (RuntimeError, subprocess.SubprocessError, OSError) as exc:
        print(f"GPU admission blocked: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
