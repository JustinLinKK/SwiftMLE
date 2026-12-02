"""Count genuine executed search candidates without initial draft nodes."""

from dataclasses import dataclass


@dataclass(frozen=True)
class NonDraftCandidateProgress:
    executed: int = 0
    preflight_rejected: int = 0

    @property
    def attempted(self) -> int:
        return self.executed + self.preflight_rejected

    def exhausted(self, target: int) -> bool:
        return self.executed < target and self.attempted >= 3 * target

    def should_submit(self, target: int, in_flight: int) -> bool:
        return not self.exhausted(target) and self.executed + in_flight < target


def non_draft_candidate_progress(journal: object) -> NonDraftCandidateProgress:
    """Count only nonempty code that actually reached a candidate terminal."""
    executed = rejected = 0
    for node in journal.nodes:
        if getattr(node, "stage", None) in {"root", "draft"} or node.exec_time is None:
            continue
        if node.exc_type == "PreflightRejected":
            rejected += 1
        elif (getattr(node, "is_buggy", None) is not None
              and isinstance(getattr(node, "code", None), str)
              and node.code.strip()):
            executed += 1
    return NonDraftCandidateProgress(executed, rejected)
