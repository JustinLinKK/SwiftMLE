"""Start a durable Docker candidate event stream for an A10G baseline run."""

from __future__ import annotations

from pathlib import Path
import re
import subprocess
import time


def start_event_watcher(run_root: Path, since_utc: str) -> dict[str, object]:
    """Replay events from before controller launch, then follow new candidates."""
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", since_utc) is None:
        raise ValueError("Docker event start time must be UTC RFC 3339 seconds")
    output = run_root / "docker_events.jsonl"
    errors = run_root / "docker_events.err.log"
    command = [
        "nohup", "docker", "events", "--since", since_utc,
        "--filter", "type=container", "--filter", "label=lightning.node_id",
        "--format", "{{json .}}",
    ]
    with output.open("xb") as stream, errors.open("xb") as error_stream:
        try:
            watcher = subprocess.Popen(
                command, stdin=subprocess.DEVNULL, stdout=stream,
                stderr=error_stream, start_new_session=True,
            )
        except OSError as error:
            return {"pid": None, "since_utc": since_utc,
                    "healthy_at_launch": False, "error": type(error).__name__}
    time.sleep(0.3)
    exit_code = watcher.poll()
    return {"pid": watcher.pid, "since_utc": since_utc,
            "healthy_at_launch": exit_code is None,
            "early_exit_code": exit_code}
