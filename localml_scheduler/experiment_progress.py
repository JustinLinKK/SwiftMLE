"""Count actual candidate executions separately from generated search nodes."""

from dataclasses import dataclass
import signal
import threading
import time
from typing import Callable


@dataclass(frozen=True)
class CandidateProgress:
    executed: int = 0
    preflight_rejected: int = 0

    @property
    def attempted(self) -> int:
        return self.executed + self.preflight_rejected

    @classmethod
    def from_journal(cls, journal: object) -> "CandidateProgress":
        executed = rejected = 0
        for node in journal.nodes:
            if node.exec_time is None:
                continue
            if node.exc_type == "PreflightRejected":
                rejected += 1
            else:
                executed += 1
        return cls(executed=executed, preflight_rejected=rejected)

    def exhausted(self, target: int) -> bool:
        """Bound futile generation if the checker rejects every draft."""
        return self.executed < target and self.attempted >= 3 * target

    def should_submit(self, target: int, in_flight: int) -> bool:
        return (
            not self.exhausted(target)
            and self.executed + in_flight < target
        )


@dataclass
class NoProgressGuard:
    """Bound completed search tasks that add nothing to the journal."""

    journal_nodes: int
    max_empty_completions: int
    empty_completions: int = 0

    @property
    def stalled(self) -> bool:
        return self.empty_completions >= self.max_empty_completions

    def observe(self, *, journal_nodes: int) -> bool:
        if journal_nodes > self.journal_nodes:
            self.empty_completions = 0
            self.journal_nodes = journal_nodes
        else:
            self.empty_completions += 1
        return not self.stalled


class TimeLimitDrainGuard:
    """Trigger graceful drain on time_limit or SIGTERM so active training finishes."""

    def __init__(
        self,
        *,
        time_limit_seconds: float | None,
        start_time: float | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        limit = float(time_limit_seconds) if time_limit_seconds is not None else 0.0
        self._limit = limit if limit > 0.0 else None
        self._clock = clock
        self._start = float(start_time) if start_time is not None else clock()
        self._stop_requested = threading.Event()
        self._previous_term_handler = None
        self._installed = False

    @classmethod
    def from_agent(cls, agent: object, cfg: object | None = None) -> "TimeLimitDrainGuard":
        """Build a drain guard from an agent's wall-clock start_time and agent.time_limit."""
        acfg = getattr(agent, "acfg", None) or getattr(cfg, "agent", None)
        limit = getattr(acfg, "time_limit", None)
        start = getattr(agent, "start_time", None)
        return cls(time_limit_seconds=limit, start_time=start)

    def request_stop(self) -> None:
        self._stop_requested.set()

    def time_expired(self) -> bool:
        return self._limit is not None and (self._clock() - self._start) >= self._limit

    def should_stop(self) -> bool:
        return self._stop_requested.is_set() or self.time_expired()

    def __enter__(self) -> "TimeLimitDrainGuard":
        if threading.current_thread() is threading.main_thread():
            def _handle_term(_signum: int, _frame: object) -> None:
                self.request_stop()

            self._previous_term_handler = signal.signal(signal.SIGTERM, _handle_term)
            self._installed = True
        return self

    def __exit__(self, *_exc: object) -> None:
        if self._installed and threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGTERM, self._previous_term_handler)
            self._installed = False
