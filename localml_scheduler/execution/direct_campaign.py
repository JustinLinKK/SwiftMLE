"""Prepare one direct candidate with speculative staged checking.

Callers must supply a statically admitted, immutable source and a trusted
candidate runner. A missing staged contract is a launch error, not a pass.
"""

from pathlib import Path

from .direct_coordinator import run_speculative_admitted
from .direct_socket import run_socket_candidate


def run_prepared_direct(
    admission, node_id: str, peak_mb: float, source: Path, run_root: Path,
    workspace: Path, socket: Path, timeout_seconds: float,
    static_report: dict, staged, review_attempt=None,
):
    from Preflight_checker.plugin import StagedPreflight

    if not isinstance(static_report, dict) or static_report.get("admitted") is not True:
        raise ValueError("direct candidate requires an admitted static report")
    if staged is None and review_attempt is None:
        raise ValueError("direct candidate requires a staged CPU contract")

    source_text = source.read_text(encoding="utf-8")
    if review_attempt is not None and not review_attempt.matches(
        source_text, node_id=node_id, workspace=workspace,
    ):
        review_attempt.discard()
        review_attempt = None
    if staged is None and review_attempt is None:
        raise ValueError("direct candidate requires a matching staged CPU contract")

    def execute(start, cancelled):
        return run_socket_candidate(
            socket, node_id, source, run_root,
            timeout_seconds=timeout_seconds, on_started=start,
            cancel_requested=cancelled,
        )

    def check(submit, cancel):
        if review_attempt is not None:
            return review_attempt.activate(submit=submit, cancel=cancel)
        return StagedPreflight().run(
            source_text, workspace=workspace,
            node_id=node_id, submit=submit, cancel=cancel, staged=staged,
            static_report=static_report, execution_timeout_seconds=timeout_seconds,
        )

    return run_speculative_admitted(admission, node_id, peak_mb, execute, check, wait_for_memory=True)
