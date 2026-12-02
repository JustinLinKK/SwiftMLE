"""Audit a balanced real-generated-code Petfinder A100 fixed-step trial."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean, median


ARMS = (
    ("serial", "rep1"),
    ("parallel", "rep1"),
    ("parallel", "rep2"),
    ("serial", "rep2"),
)


def read_process(path: Path, steps: int, source_sha256: str) -> dict:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    starts = [row for row in rows if row.get("kind") == "probe_start"]
    finishes = [row for row in rows if row.get("kind") == "probe_complete"]
    updates = [row for row in rows if row.get("kind") == "optimizer_step"]
    loads = [row for row in rows if row.get("kind") == "batch_load"]
    if (len(starts) != 1 or len(finishes) != 1
            or [row.get("step") for row in updates] != list(range(1, steps + 1))
            or finishes[0].get("steps") != steps
            or finishes[0].get("source_sha256") != source_sha256
            or not loads or updates[-1].get("batch_load_count") != len(loads)):
        raise ValueError(f"incomplete or mismatched fixed-step evidence: {path}")
    intervals = [row.get("interval_s") for row in updates[1:]]
    if any(not isinstance(value, (int, float)) or value <= 0 for value in intervals):
        raise ValueError(f"invalid synchronized step intervals: {path}")
    load_seconds = [row["duration_s"] for row in loads]
    if any(not isinstance(value, (int, float)) or value < 0 for value in load_seconds):
        raise ValueError(f"invalid data-loading durations: {path}")
    first_load = loads[0]["elapsed_s"] - loads[0]["duration_s"]
    if first_load < 0 or updates[0]["elapsed_s"] < loads[0]["elapsed_s"]:
        raise ValueError(f"event order is invalid: {path}")
    return {
        "steps": steps,
        "time_to_first_batch_s": first_load,
        "time_to_first_completed_update_s": updates[0]["elapsed_s"],
        "mean_synchronized_interval_s": mean(intervals),
        "median_synchronized_interval_s": median(intervals),
        "mean_data_load_s": mean(load_seconds),
        "total_data_load_s": sum(load_seconds),
        "total_optimizer_step_s": sum(row["optimizer_duration_s"] for row in updates),
        "peak_cuda_allocated_mib": max(row["cuda_peak_allocated_mib"] for row in updates),
        "peak_rss_mib": max(row["rss_peak_mib"] for row in updates),
        "probe_complete_elapsed_s": finishes[0]["elapsed_s"],
    }


def read_arm(root: Path, arm: str, rep: str) -> dict:
    directory = root / f"a100_{arm}32_{rep}_20261106"
    result = json.loads((directory / "result.json").read_text())
    if (result.get("schema") != "real_generated_fixed_step_trial_v1"
            or result.get("arm") != arm or result.get("steps") != 32
            or result.get("ok") is not True
            or len(result.get("processes", [])) != 2
            or any(row.get("exit_code") != 86 for row in result["processes"])):
        raise ValueError(f"arm did not complete both fixed-step processes: {directory}")
    processes = [read_process(directory / f"process_{index}/events.jsonl", 32,
                              result["source_sha256"]) for index in (1, 2)]
    launches = [row["launch_offset_s"] for row in result["processes"]]
    if arm == "serial":
        if launches[1] < result["processes"][0]["finish_offset_s"]:
            raise ValueError("serial processes overlapped")
    elif launches[1] >= launches[0] + processes[0]["probe_complete_elapsed_s"]:
        raise ValueError("parallel processes did not overlap")
    return {
        "arm": arm, "rep": rep,
        "wall_elapsed_s": result["elapsed_s"],
        "gpu": result["gpu"], "pod_hostname": result["pod_hostname"],
        "source_sha256": result["source_sha256"],
        "probe_sha256": result["probe_sha256"],
        "gpu_used_peak_mib": result["gpu_used_peak_mib"],
        "host_available_min_gib": result["host_available_min_gib"],
        "cpu_throttled_usec_delta": result.get("cpu_throttled_usec_delta"),
        "processes": processes,
    }


def analyze(root: Path) -> dict:
    arms = [read_arm(root, arm, rep) for arm, rep in ARMS]
    if len({json.dumps(row["gpu"], sort_keys=True) for row in arms}) != 1:
        raise ValueError("arms did not use the same assigned GPU")
    if len({row["pod_hostname"] for row in arms}) != 1:
        raise ValueError("arms did not run in the same Pod")
    for key in ("source_sha256", "probe_sha256"):
        if len({row[key] for row in arms}) != 1:
            raise ValueError(f"arms did not use the same {key}")
    serial = [row for row in arms if row["arm"] == "serial"]
    parallel = [row for row in arms if row["arm"] == "parallel"]
    serial_wall = mean(row["wall_elapsed_s"] for row in serial)
    parallel_wall = mean(row["wall_elapsed_s"] for row in parallel)
    serial_step = mean(p["mean_synchronized_interval_s"] for row in serial
                       for p in row["processes"])
    parallel_step = mean(p["mean_synchronized_interval_s"] for row in parallel
                         for p in row["processes"])
    return {
        "schema": "real_generated_a100_abba_analysis_v1",
        "order": [f"{arm}_{rep}" for arm, rep in ARMS],
        "gpu": arms[0]["gpu"], "pod_hostname": arms[0]["pod_hostname"],
        "source_sha256": arms[0]["source_sha256"],
        "probe_sha256": arms[0]["probe_sha256"],
        "serial_wall_mean_s": serial_wall,
        "parallel_wall_mean_s": parallel_wall,
        "serial_over_parallel_wall_ratio": serial_wall / parallel_wall,
        "serial_synchronized_step_mean_s": serial_step,
        "parallel_synchronized_step_mean_s": parallel_step,
        "parallel_per_process_step_slowdown": parallel_step / serial_step,
        "steady_aggregate_step_throughput_ratio": 2 * serial_step / parallel_step,
        "serial_data_load_mean_s": mean(p["mean_data_load_s"] for row in serial
                                        for p in row["processes"]),
        "parallel_data_load_mean_s": mean(p["mean_data_load_s"] for row in parallel
                                          for p in row["processes"]),
        "serial_time_to_first_batch_mean_s": mean(p["time_to_first_batch_s"]
                                                  for row in serial for p in row["processes"]),
        "parallel_time_to_first_batch_mean_s": mean(p["time_to_first_batch_s"]
                                                    for row in parallel for p in row["processes"]),
        "arms": arms,
        "limitation": "32 updates are a partial epoch; full-run speedup and adaptive scheduler use remain unproven",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = analyze(args.root)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "arms"}, indent=2))


if __name__ == "__main__":
    main()
