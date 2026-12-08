from __future__ import annotations

import os
import signal
import threading
import time
from types import SimpleNamespace

from localml_scheduler.experiment_progress import TimeLimitDrainGuard
from localml_scheduler.scheduler.candidate_supply import (
    CandidateReceipt,
    CandidateSupplyPipeline,
)


def test_time_limit_drain_guard_triggers_on_deadline_and_sigterm() -> None:
    now = [100.0]
    guard = TimeLimitDrainGuard(time_limit_seconds=30.0, start_time=100.0, clock=lambda: now[0])
    assert not guard.should_stop()

    now[0] = 129.5
    assert not guard.should_stop()
    now[0] = 130.0
    assert guard.time_expired()
    assert guard.should_stop()

    prev = signal.getsignal(signal.SIGTERM)
    sig_guard = TimeLimitDrainGuard(time_limit_seconds=0.0)
    with sig_guard:
        assert not sig_guard.should_stop()
        os.kill(os.getpid(), signal.SIGTERM)
        assert sig_guard.should_stop()
    assert signal.getsignal(signal.SIGTERM) == prev


def test_candidate_supply_pipeline_drains_active_training_without_starting_new_work() -> None:
    started_exec = threading.Event()
    release_exec = threading.Event()
    stop_flag = threading.Event()
    produced: list[str] = []
    executed_ids: list[str] = []
    finalized_ids: list[str] = []
    counter = [0]
    lock = threading.Lock()

    def select_parent() -> int | None:
        with lock:
            counter[0] += 1
            return counter[0]

    def produce(parent: int) -> SimpleNamespace:
        cid = f"node-{parent}"
        with lock:
            produced.append(cid)
        return SimpleNamespace(id=cid)

    def execute(candidate: SimpleNamespace) -> CandidateReceipt[object]:
        executed_ids.append(candidate.id)
        started_exec.set()
        assert release_exec.wait(timeout=5.0)
        return CandidateReceipt(node_id=candidate.id, started=True, terminal=True)

    def finalize(candidate: SimpleNamespace, _receipt: CandidateReceipt[object]) -> bool:
        finalized_ids.append(candidate.id)
        return False

    pipeline = CandidateSupplyPipeline(
        target_executed=10,
        generation_workers=2,
        execution_slots=1,
        max_prefetch=2,
        should_stop=stop_flag.is_set,
        select_parent=select_parent,
        produce=produce,
        candidate_id=lambda node: str(node.id),
        execute=execute,
        finalize=finalize,
    )

    result_box: list[object] = []

    def _run() -> None:
        result_box.append(pipeline.run())

    worker = threading.Thread(target=_run)
    worker.start()

    assert started_exec.wait(timeout=5.0)
    # Give producer a brief moment to prefetch into `ready`, then expire time limit.
    time.sleep(0.05)
    stop_flag.set()
    release_exec.set()
    worker.join(timeout=5.0)

    assert not worker.is_alive()
    assert len(result_box) == 1
    assert result_box[0].executed == 1
    assert executed_ids == ["node-1"]
    assert finalized_ids == ["node-1"]
