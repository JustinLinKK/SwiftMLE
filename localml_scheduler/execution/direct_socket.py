"""Execute a prepared candidate through the trusted socket, outside the scheduler.

The caller owns durable admission and evaluation. A container result without a
verified Python-process start is ambiguous and must not be counted as a node.
"""

import math
from pathlib import Path
from typing import Callable


def run_socket_candidate(
    socket: Path,
    node_id: str,
    source: Path,
    run_root: Path,
    *,
    timeout_seconds: float,
    on_started: Callable[[], None],
    cancel_requested: Callable[[], bool] | None = None,
):
    from .candidate_runner_service import submit_candidate

    if not isinstance(node_id, str) or not node_id:
        raise ValueError("node id must be a nonempty string")
    if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)) or not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("candidate timeout must be positive and finite")
    root = Path(run_root).resolve(strict=True)
    script = Path(source).resolve(strict=True)
    if not script.is_file() or not script.is_relative_to(root):
        raise ValueError("candidate source must be a file inside run root")
    result = submit_candidate(
        Path(socket), node_id, str(script.relative_to(root)),
        timeout_seconds=timeout_seconds,
        on_started=lambda _pid: on_started(),
        **({"cancel_requested": cancel_requested} if cancel_requested is not None else {}),
    )
    outcome = (
        "cancelled" if result.cancelled else
        "failed" if result.timed_out or result.exit_code != 0 else
        "completed"
    )
    return outcome, result
