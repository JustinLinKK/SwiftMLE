"""Count actual candidate executions separately from generated search nodes."""

from dataclasses import dataclass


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
