"""Compare two completed Petfinder agent runs from candidate lifecycle evidence.

This compares first-candidate-start to last-candidate-terminal elapsed time.
The caller must separately verify task, model, agent, hardware, and protocol
identity; event rows alone do not establish those facts or score comparability.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from statistics import median


def _time(value: object) -> datetime:
    if not isinstance(value, str):
        raise ValueError("candidate event has no timestamp")
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if result.tzinfo is None:
        raise ValueError("candidate event timestamp lacks a time zone")
    return result.astimezone(timezone.utc)


def audit_events(path: Path, *, expected: int = 50) -> dict:
    starts: dict[str, datetime] = {}
    terminals: dict[str, datetime] = {}
    kinds = Counter()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            kind = row.get("event_type")
            kinds[kind] += 1
            if kind not in {"candidate_started", "candidate_finished"}:
                raise ValueError(f"unexpected candidate event type: {kind!r}")
            node_id = row.get("node_id")
            if not isinstance(node_id, str) or not node_id:
                raise ValueError("candidate event lacks a node ID")
            target = starts if kind == "candidate_started" else terminals
            if node_id in target:
                raise ValueError(f"duplicate {kind} event for {node_id}")
            target[node_id] = _time(row.get("created_at"))
    if len(starts) != expected or len(terminals) != expected or set(starts) != set(terminals):
        raise ValueError(
            f"expected {expected} distinct matched starts and terminals; "
            f"found {len(starts)} starts and {len(terminals)} terminals"
        )
    durations = []
    intervals = []
    for node_id, start in starts.items():
        finish = terminals[node_id]
        if finish <= start:
            raise ValueError(f"candidate {node_id} has a nonpositive execution interval")
        durations.append((finish - start).total_seconds())
        intervals.extend(((start, 1), (finish, -1)))
    active = maximum_active = 0
    for _, change in sorted(intervals, key=lambda item: (item[0], item[1])):
        active += change
        if active < 0:
            raise ValueError("candidate terminal precedes a start")
        maximum_active = max(maximum_active, active)
    if active:
        raise ValueError("unmatched candidate interval")
    span_seconds = (max(terminals.values()) - min(starts.values())).total_seconds()
    return {
        "matched_candidates": expected,
        "node_ids": sorted(starts),
        "first_start": min(starts.values()).isoformat(),
        "last_terminal": max(terminals.values()).isoformat(),
        "candidate_span_seconds": span_seconds,
        "median_candidate_seconds": median(durations),
        "maximum_simultaneous_candidates": maximum_active,
        "event_types": dict(kinds),
    }


def audit_scheduler_events(
    path: Path, *, expected: int = 50, results_dir: Path | None = None
) -> dict:
    """Audit scheduler lifecycle, excluding only unstarted queued cancellations."""
    starts: dict[str, datetime] = {}
    terminals: dict[str, tuple[datetime, str]] = {}
    result_names: set[str] = set()
    node_ids: set[str] = set()
    unstarted_cancellations: dict[str, dict] = {}
    kinds = Counter()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            kind = row.get("event_type")
            kinds[kind] += 1
            if kind not in {"job_started", "job_completed", "job_failed", "job_cancelled"}:
                continue
            job_id = row.get("job_id")
            if not isinstance(job_id, str) or not job_id:
                raise ValueError("scheduler lifecycle event lacks a job ID")
            moment = _time(row.get("created_at"))
            if kind == "job_started":
                if job_id in starts or job_id in unstarted_cancellations:
                    raise ValueError(f"duplicate scheduler start for {job_id}")
                starts[job_id] = moment
                continue
            if job_id in terminals or job_id in unstarted_cancellations:
                raise ValueError(f"duplicate scheduler terminal for {job_id}")
            payload = row.get("payload") or {}
            if kind == "job_cancelled" and job_id not in starts:
                if payload.get("queued") is not True:
                    raise ValueError(f"unstarted cancellation {job_id} lacks queued evidence")
                unstarted_cancellations[job_id] = row
                continue
            result_path = payload.get("execution_result_path")
            if not isinstance(result_path, str) or not result_path:
                raise ValueError(f"started terminal {job_id} lacks an execution result path")
            stem = Path(result_path).stem
            if not stem.startswith("result_") or len(stem) <= len("result_"):
                raise ValueError(f"started terminal {job_id} has an invalid result node ID")
            node_id = stem.removeprefix("result_")
            if node_id in node_ids:
                raise ValueError(f"duplicate result node ID {node_id}")
            node_ids.add(node_id)
            result_names.add(Path(result_path).name)
            terminals[job_id] = (moment, node_id)
    if len(starts) != expected or len(terminals) != expected or set(starts) != set(terminals):
        raise ValueError(
            f"expected {expected} distinct matched scheduler starts and terminals; "
            f"found {len(starts)} starts and {len(terminals)} terminals"
        )
    durations = []
    intervals = []
    for job_id, start in starts.items():
        finish, _ = terminals[job_id]
        if finish <= start:
            raise ValueError(f"scheduler job {job_id} has a nonpositive execution interval")
        durations.append((finish - start).total_seconds())
        intervals.extend(((start, 1), (finish, -1)))
    active = maximum_active = 0
    for _, change in sorted(intervals, key=lambda item: (item[0], item[1])):
        active += change
        if active < 0:
            raise ValueError("scheduler terminal precedes a start")
        maximum_active = max(maximum_active, active)
    if active:
        raise ValueError("unmatched scheduler interval")
    if results_dir is not None:
        root = results_dir.resolve(strict=True)
        if not root.is_dir():
            raise ValueError("treatment execution result root is not a directory")
        actual_names = {p.name for p in root.glob("result_*.json")}
        if actual_names != result_names:
            raise ValueError("treatment execution result files do not match scheduler terminals")
        for name in result_names:
            result_file = (root / name).resolve(strict=True)
            result_file.relative_to(root)
            result = json.loads(result_file.read_text(encoding="utf-8"))
            elapsed = result.get("exec_time")
            if (not isinstance(elapsed, (int, float)) or isinstance(elapsed, bool)
                    or not math.isfinite(elapsed) or elapsed <= 0
                    or not isinstance(result.get("term_out"), list)):
                raise ValueError(f"scheduler result {name} lacks execution evidence")
    span_seconds = (max(finish for finish, _ in terminals.values()) - min(starts.values())).total_seconds()
    return {
        "matched_candidates": expected,
        "node_ids": sorted(node_ids),
        "first_start": min(starts.values()).isoformat(),
        "last_terminal": max(finish for finish, _ in terminals.values()).isoformat(),
        "candidate_span_seconds": span_seconds,
        "median_candidate_seconds": median(durations),
        "maximum_simultaneous_candidates": maximum_active,
        "unstarted_queued_cancellations": len(unstarted_cancellations),
        "event_types": dict(kinds),
    }


def audit_journal(path: Path, *, expected: int = 50) -> set[str]:
    """Match lifecycle IDs to positively timed, evaluated journal nodes."""
    journal = json.loads(path.read_text(encoding="utf-8"))
    nodes = journal.get("nodes")
    if not isinstance(nodes, list) or sum(node.get("stage") == "root" for node in nodes) != 1:
        raise ValueError("journal must contain exactly one root")
    executed = [node for node in nodes if node.get("stage") != "root"
                and node.get("exec_time") is not None
                and node.get("exc_type") != "PreflightRejected"]
    if len(executed) != expected:
        raise ValueError(f"expected {expected} evaluated journal nodes, found {len(executed)}")
    ids: set[str] = set()
    steps: set[int] = set()
    for node in executed:
        node_id, step, elapsed = node.get("id"), node.get("step"), node.get("exec_time")
        if not isinstance(node_id, str) or not node_id or node_id in ids:
            raise ValueError("evaluated journal node ID is absent or duplicated")
        if type(step) is not int or step < 1 or step in steps:
            raise ValueError("evaluated journal step is invalid or duplicated")
        if (not isinstance(elapsed, (int, float)) or isinstance(elapsed, bool)
                or not math.isfinite(elapsed) or elapsed <= 0):
            raise ValueError(f"evaluated journal node {node_id} lacks positive execution time")
        ids.add(node_id)
        steps.add(step)
    return ids


def audit_worker_timing(path: Path, candidate: dict) -> dict:
    """Use container start and terminal times for the end-to-end run wall."""
    status = json.loads(path.read_text(encoding="utf-8"))
    if type(status.get("exit_code")) is not int or status["exit_code"] != 0:
        raise ValueError("campaign worker did not exit zero")
    started = _time(status.get("started_at"))
    finished = _time(status.get("finished_at"))
    first_candidate = _time(candidate["first_start"])
    last_candidate = _time(candidate["last_terminal"])
    if not started <= first_candidate < last_candidate <= finished:
        raise ValueError("worker lifetime does not enclose all candidate executions")
    return {"started_at": started.isoformat(), "finished_at": finished.isoformat(),
            "worker_elapsed_seconds": (finished - started).total_seconds()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-events", required=True, type=Path)
    parser.add_argument("--treatment-events", required=True, type=Path)
    parser.add_argument("--baseline-journal", required=True, type=Path)
    parser.add_argument("--treatment-journal", required=True, type=Path)
    parser.add_argument("--baseline-worker-timing", required=True, type=Path)
    parser.add_argument("--treatment-worker-timing", required=True, type=Path)
    parser.add_argument("--treatment-results-dir", required=True, type=Path)
    parser.add_argument("--agent", required=True, choices=("MLEvolve", "ML-Master"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    baseline = audit_events(args.baseline_events)
    treatment = audit_scheduler_events(
        args.treatment_events, results_dir=args.treatment_results_dir
    )
    if set(baseline["node_ids"]) != audit_journal(args.baseline_journal):
        raise ValueError("baseline event IDs do not match evaluated journal nodes")
    if set(treatment["node_ids"]) != audit_journal(args.treatment_journal):
        raise ValueError("treatment result IDs do not match evaluated journal nodes")
    baseline_worker = audit_worker_timing(args.baseline_worker_timing, baseline)
    treatment_worker = audit_worker_timing(args.treatment_worker_timing, treatment)
    report = {
        "schema": "petfinder_agent_candidate_span_comparison_v1",
        "agent": args.agent,
        "baseline": baseline,
        "treatment": treatment,
        "baseline_worker": baseline_worker,
        "treatment_worker": treatment_worker,
        "baseline_over_treatment_worker_wall_ratio": (
            baseline_worker["worker_elapsed_seconds"] /
            treatment_worker["worker_elapsed_seconds"]
        ),
        "baseline_over_treatment_span_ratio": (
            baseline["candidate_span_seconds"] / treatment["candidate_span_seconds"]
        ),
        "limitation": (
            "Worker wall includes setup, generation and execution after container start; "
            "it excludes Kubernetes scheduling wait. Verify task, model, hardware, "
            "agent configuration, source, and validation protocol separately before "
            "interpreting speed or quality."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
