"""Bounded candidate supply that does not consume training slots while generating.

This controller is agent-agnostic. ``select_parent`` must atomically *claim* an
eligible parent according to the agent's branch and dependency rules. ``execute``
must use the existing scheduler and return actual started/terminal evidence;
submitting a future is not evidence that a candidate executed.
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from typing import Callable, Generic, TypeVar


ParentT = TypeVar("ParentT")
CandidateT = TypeVar("CandidateT")
IdT = TypeVar("IdT")


class SupplyExhausted(RuntimeError):
    """No dependency-eligible parent can supply the remaining executions."""


@dataclass(frozen=True, slots=True)
class CandidateReceipt(Generic[IdT]):
    node_id: IdT
    started: bool
    terminal: bool
    buggy: bool = False
    result: object | None = None


@dataclass(frozen=True, slots=True)
class SupplyResult:
    executed: int
    preflight_rejected: int
    buggy_executed: int


class CandidateSupplyPipeline(Generic[ParentT, CandidateT]):
    """Run independent generation and execution pools with exact node accounting."""

    def __init__(
        self,
        *,
        target_executed: int,
        generation_workers: int,
        execution_slots: int,
        max_prefetch: int,
        max_generation_attempts: int | None = None,
        should_stop: Callable[[], bool] | None = None,
        select_parent: Callable[[], ParentT | None],
        produce: Callable[[ParentT], CandidateT | None],
        candidate_id: Callable[[CandidateT], str],
        execute: Callable[[CandidateT], CandidateReceipt[object]],
        finalize: Callable[[CandidateT, CandidateReceipt[object]], bool | None],
    ) -> None:
        for label, value in (
            ("target_executed", target_executed),
            ("generation_workers", generation_workers),
            ("execution_slots", execution_slots),
            ("max_prefetch", max_prefetch),
        ):
            if value < 1:
                raise ValueError(f"{label} must be positive")
        self.target_executed = target_executed
        self.generation_workers = generation_workers
        self.execution_slots = execution_slots
        self.max_prefetch = max_prefetch
        self.max_generation_attempts = (
            max_generation_attempts
            if max_generation_attempts is not None
            else 3 * target_executed
        )
        if self.max_generation_attempts < target_executed:
            raise ValueError("max_generation_attempts must cover the execution target")
        self.select_parent = select_parent
        self.produce = produce
        self.candidate_id = candidate_id
        self.execute = execute
        self.finalize = finalize
        self.should_stop = should_stop

    def run(self) -> SupplyResult:
        executed = rejected = buggy = 0
        attempts_claimed = 0
        draining = False
        seen_ids: set[str] = set()
        ready: deque[CandidateT] = deque()
        generating: dict[Future[CandidateT | None], ParentT] = {}
        running: dict[Future[CandidateReceipt[object]], CandidateT] = {}
        reviewing: dict[Future[bool | None], CandidateReceipt[object]] = {}

        with (
            ThreadPoolExecutor(max_workers=self.generation_workers) as producers,
            ThreadPoolExecutor(max_workers=self.execution_slots) as executors,
            ThreadPoolExecutor(max_workers=self.generation_workers) as reviewers,
        ):
            while True:
                if not draining and self.should_stop is not None and self.should_stop():
                    draining = True
                if draining and ready:
                    ready.clear()

                if not (
                    (not draining and executed < self.target_executed)
                    or generating
                    or running
                    or ready
                    or reviewing
                ):
                    break

                while not draining and ready and len(running) < self.execution_slots:
                    candidate = ready.popleft()
                    running[executors.submit(self.execute, candidate)] = candidate

                while (
                    not draining
                    and len(generating) < self.generation_workers
                    and len(generating) + len(ready) < self.max_prefetch
                    and executed + len(running) + len(ready) + len(generating)
                    < self.target_executed
                    and attempts_claimed < self.max_generation_attempts
                ):
                    parent = self.select_parent()
                    if parent is None:
                        break
                    attempts_claimed += 1
                    generating[producers.submit(self.produce, parent)] = parent

                if not generating and not running and not reviewing:
                    if ready and not draining:
                        continue
                    if draining:
                        break
                    raise SupplyExhausted(
                        f"Only {executed}/{self.target_executed} candidates executed "
                        f"after {attempts_claimed} generation attempts"
                    )

                wait_timeout = 1.0 if self.should_stop is not None else None
                done, _ = wait(
                    (*generating, *running, *reviewing),
                    return_when=FIRST_COMPLETED,
                    timeout=wait_timeout,
                )
                if not done:
                    continue
                # An evaluated parent becomes eligible only after its review
                # completes; a raw GPU terminal does not release descendants.
                for future in done & reviewing.keys():
                    receipt = reviewing.pop(future)
                    reviewed_buggy = future.result()
                    if receipt.started:
                        buggy += int(receipt.buggy or bool(reviewed_buggy))
                for future in done & running.keys():
                    candidate = running.pop(future)
                    receipt = future.result()
                    if str(receipt.node_id) != self.candidate_id(candidate):
                        raise ValueError("execution receipt has the wrong candidate ID")
                    if receipt.terminal and not receipt.started:
                        raise RuntimeError("terminal candidate has no start event")
                    if receipt.started and not receipt.terminal:
                        raise RuntimeError("candidate started without a terminal event")
                    reviewing[reviewers.submit(self.finalize, candidate, receipt)] = receipt
                    if receipt.started:
                        executed += 1
                    else:
                        rejected += 1

                for future in done & generating.keys():
                    generating.pop(future)
                    candidate = future.result()
                    if candidate is None:
                        continue
                    node_id = self.candidate_id(candidate)
                    if node_id in seen_ids:
                        raise ValueError(f"duplicate generated candidate ID: {node_id}")
                    seen_ids.add(node_id)
                    if not draining and not (self.should_stop is not None and self.should_stop()):
                        ready.append(candidate)

        return SupplyResult(executed, rejected, buggy)
