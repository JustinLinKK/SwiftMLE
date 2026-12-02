"""Coordinate a reservation and an explicitly acknowledged candidate lifecycle.

The execution adapter must call the start callback only on independent proof of
execution and must return a verified terminal outcome. This module does not
launch candidates, manage the scheduler, or reconcile leases after a crash.
"""


def run_admitted(admission, node_id, peak_mb, execute, *, wait_for_memory=False):
    import time

    while True:
        decision = admission.reserve(node_id, peak_mb)
        if decision != 'memory_busy' or not wait_for_memory:
            break
        time.sleep(0.1)
    if decision != 'direct':
        return decision, None
    started = False

    def mark_started():
        nonlocal started
        if started:
            raise ValueError('candidate already started')
        admission.mark_started(node_id)
        started = True

    try:
        outcome, result = execute(mark_started)
        if not started and outcome == 'not_started':
            admission.release(node_id)
            return 'direct', result
        if not started:
            raise ValueError('candidate execution was not acknowledged')
        if outcome not in {'completed', 'failed', 'cancelled'}:
            raise ValueError('invalid candidate terminal outcome')
    except BaseException:
        if not started:
            admission.mark_uncertain(node_id)
        # An exception is not proof of either a terminal event or no start.
        # Retain the lease until a controller reconciles the candidate handle.
        raise
    admission.finish(node_id, outcome)
    return 'direct', result


def run_speculative_admitted(admission, node_id, peak_mb, execute, check, *, wait_for_memory=False):
    """Run the checker and admitted candidate together using caller-proven lifecycle events.

    execute(start, cancelled) must acknowledge a real start and return a verified
    (terminal outcome, result) pair; check provides the speculative callbacks.
    """
    from .direct_speculative import run_direct_speculatively

    def coordinated(start):
        decision, result = run_direct_speculatively(
            node_id, lambda cancelled: execute(start, cancelled), check
        )
        if result is None:
            return 'not_started', (decision, None)
        terminal, candidate_result = result
        return terminal, (decision, candidate_result)

    return run_admitted(admission, node_id, peak_mb, coordinated, wait_for_memory=wait_for_memory)
