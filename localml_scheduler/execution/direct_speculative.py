"""Coordinate a direct candidate with a speculative checker callback.

Callers must supply isolated execution, validated source, admission, and
durable start/terminal evidence. This helper does not implement those gates.
"""
from concurrent.futures import ThreadPoolExecutor
from threading import Event


def run_direct_speculatively(node_id, execute, check):
    if not isinstance(node_id, str) or not node_id:
        raise ValueError("node id must be a nonempty string")
    cancelled = Event()
    future = None
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="direct-candidate") as pool:
        def submit():
            nonlocal future
            if future is not None:
                raise ValueError("candidate already submitted")
            future = pool.submit(execute, cancelled.is_set)
            return node_id

        def cancel(job_id):
            if future is None or job_id != node_id:
                raise ValueError("invalid candidate cancellation")
            cancelled.set()

        try:
            outcome = check(submit, cancel)
            if not isinstance(outcome, dict) or outcome.get("job_id") != (node_id if future else None):
                raise ValueError("checker outcome does not match submission")
            if (future is None and outcome.get("status") == "staged_inconclusive"
                    and outcome.get("reason") != "candidate_source_mismatch"):
                outcome = {**outcome, "job_id": submit()}
            result = future.result() if future is not None else None
            return outcome, result
        except BaseException:
            cancelled.set()
            if future is not None:
                try:
                    future.result()
                except BaseException:
                    pass
            raise
