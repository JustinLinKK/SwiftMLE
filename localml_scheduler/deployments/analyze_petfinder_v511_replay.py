"""Audit matched 50-program Petfinder serial and v5.1.1 replay outcomes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median


def _events(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _arm(path: Path, expected_arm: str) -> tuple[dict, list[dict]]:
    result = json.loads((path / "result.json").read_text())
    rows = _events(path / "events.jsonl")
    candidates = result.get("candidates", [])
    if (result.get("schema") != "petfinder_fixed_replay_result_v1"
            or result.get("arm") != expected_arm
            or len(candidates) != 50
            or [item.get("step") for item in candidates] != list(range(1, 51))):
        raise ValueError(f"incomplete 50-program {expected_arm} result: {path}")
    ids = [item["node_id"] for item in candidates]
    if len(set(ids)) != 50:
        raise ValueError(f"duplicate {expected_arm} candidate identity")
    starts = [row for row in rows if row.get("kind") == "candidate_started"]
    ends = [row for row in rows if row.get("kind") == "candidate_finished"]
    if ([row.get("node_id") for row in starts] != ids
            or len(ends) != 50
            or len({row.get("node_id") for row in ends}) != 50
            or {row.get("node_id") for row in ends} != set(ids)):
        raise ValueError(f"{expected_arm} starts and terminals do not match 50 FIFO sources")
    by_id = {item["node_id"]: item for item in candidates}
    for row in starts:
        if row.get("source_sha256") != by_id[row["node_id"]]["source_sha256"]:
            raise ValueError("launched source digest differs from result")
    for row in ends:
        candidate = by_id[row["node_id"]]
        if (row.get("source_sha256") != candidate["source_sha256"]
                or row.get("exit_code") != candidate["exit_code"]):
            raise ValueError("terminal event differs from candidate result")
    for candidate in candidates:
        for stream in ("stdout", "stderr"):
            target = (path / candidate[stream]).resolve(strict=True)
            target.relative_to(path.resolve(strict=True))
            if not target.is_file():
                raise ValueError(f"missing candidate {stream}")
    if result.get("makespan_seconds", 0) <= 0:
        raise ValueError("nonpositive makespan")
    return result, rows


def _admissions(rows: list[dict], candidates: list[dict], arm: str) -> dict:
    kind = "baseline_admission" if arm == "baseline" else "v511_admission"
    admissions = [row for row in rows if row.get("kind") == kind]
    ids = [item["node_id"] for item in candidates]
    if [row.get("node_id") for row in admissions] != ids:
        raise ValueError(f"{arm} admissions do not match all 50 starts")
    violations = []
    for row in admissions:
        budget = row["budget_mib"]
        if (row["resident_count"] > row["alpha"]
                or row["sum_reservations_mib"] > budget
                or row["device_used_mib"] + row["reservation_mib"] > budget
                or row["host_used_mib"] + row["host_reservation_mib"] > row["host_budget_mib"]
                or (arm == "baseline" and row["alpha"] != 3)):
            violations.append(row["node_id"])
    if violations:
        raise ValueError(f"unsafe {arm} admissions: {violations}")
    return {"budget_mib": admissions[0]["budget_mib"],
            "maximum_residents_at_admission": max(row["resident_count"] for row in admissions)}


def analyze(serial_dir: Path, baseline_dir: Path, v511_dir: Path) -> dict:
    serial, serial_events = _arm(serial_dir, "serial")
    baseline, baseline_events = _arm(baseline_dir, "baseline")
    v511, v511_events = _arm(v511_dir, "v511")
    for key in ("agent", "manifest_sha256", "runner_sha256"):
        if len({result.get(key) for result in (serial, baseline, v511)}) != 1:
            raise ValueError(f"matched arms disagree on {key}")
    gpu_identity = ("name", "uuid", "total_mib")
    if any(len({result["gpu"].get(key) for result in (serial, baseline, v511)}) != 1
           for key in gpu_identity):
        raise ValueError("matched arms did not run on the same assigned A100")
    if (not v511.get("v511_controller_sha256")
            or serial.get("v511_controller_sha256") is not None
            or baseline.get("v511_controller_sha256") is not None):
        raise ValueError("scheduler-controller source receipt is invalid")
    for old, base, new in zip(serial["candidates"], baseline["candidates"], v511["candidates"]):
        identities = {(row["node_id"], row["source_sha256"]) for row in (old, base, new)}
        if len(identities) != 1:
            raise ValueError("calibration, baseline and v5.1.1 candidate cohorts differ")
    policy = json.loads((v511_dir / "v511_policy.json").read_text())
    if policy.get("source_commit") != "14b28fe62745a5e6172e675bffa228a96ec34d06":
        raise ValueError("v5.1.1 policy source commit differs")
    if policy.get("profiles_supplied") is not False:
        raise ValueError("opaque-code rate-evidence scope changed")
    if any(row.get("kind") == "decision" for row in policy.get("events", [])):
        raise ValueError("adaptive decision claimed without verified profiles")
    baseline_admission = _admissions(baseline_events, baseline["candidates"], "baseline")
    v511_admission = _admissions(v511_events, v511["candidates"], "v511")
    observed_peak = max(item["peak_gpu_mib"] for item in v511["candidates"])
    return {
        "schema": "petfinder_fixed_replay_comparison_v1",
        "scope": "same generated sources; serial calibration, three-slot baseline admission, v5.1.1 hardware prior with rate adaptation abstaining; no agent generation",
        "agent": serial["agent"],
        "gpu": serial["gpu"],
        "manifest_sha256": serial["manifest_sha256"],
        "runner_sha256": serial["runner_sha256"],
        "v511_controller_sha256": v511["v511_controller_sha256"],
        "matched_executions_per_arm": 50,
        "serial_calibration_makespan_seconds": serial["makespan_seconds"],
        "baseline_makespan_seconds": baseline["makespan_seconds"],
        "v511_makespan_seconds": v511["makespan_seconds"],
        "baseline_over_v511_speed_ratio": baseline["makespan_seconds"] / v511["makespan_seconds"],
        "serial_calibration_candidate_median_seconds": median(item["elapsed_seconds"] for item in serial["candidates"]),
        "baseline_candidate_median_seconds": median(item["elapsed_seconds"] for item in baseline["candidates"]),
        "v511_candidate_median_seconds": median(item["elapsed_seconds"] for item in v511["candidates"]),
        "baseline_completed": sum(item["exit_code"] == 0 for item in baseline["candidates"]),
        "v511_completed": sum(item["exit_code"] == 0 for item in v511["candidates"]),
        "baseline_timed_out": sum(bool(item["timed_out"]) for item in baseline["candidates"]),
        "v511_timed_out": sum(bool(item["timed_out"]) for item in v511["candidates"]),
        "v511_initial_alpha": policy["initial_alpha"],
        "v511_final_alpha": policy["final_alpha"],
        "baseline_maximum_residents_at_admission": baseline_admission["maximum_residents_at_admission"],
        "v511_maximum_residents_at_admission": v511_admission["maximum_residents_at_admission"],
        "v511_observed_whole_device_peak_mib": observed_peak,
        "v511_budget_mib": v511_admission["budget_mib"],
        "v511_observed_peak_within_budget": observed_peak <= v511_admission["budget_mib"],
        "limitation": "serial calibration and baseline ran first; cache warming may favor v5.1.1; no validated training graphs or agent-generation time",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--serial-dir", type=Path, required=True)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--v511-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = analyze(args.serial_dir, args.baseline_dir, args.v511_dir)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
