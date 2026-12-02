"""Audit the distinct whole-program calibrated Petfinder scheduler replay."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
from pathlib import Path

from localml_scheduler.deployments.report_petfinder_a10g_v511_replay import (
    COVERAGE, RMSE, TITLE, _load, _sha,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--calibrated", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--coverage", type=Path, default=COVERAGE)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text())
    rows = manifest["agents"]["mlmaster"]
    source = {row["node_id"]: row["sha256"] for row in rows}
    if len(rows) != len(source) or len(rows) != 50:
        raise ValueError("source manifest requires exactly 50 distinct programs")
    reference, _, _ = _load(args.reference, "baseline", source)
    calibrated, _, started_wall = _load(args.calibrated, "v511_calibrated", source)
    if (reference["gpu"]["uuid"] != calibrated["gpu"]["uuid"]
            or "A10G" not in calibrated["gpu"]["name"]
            or any(result["manifest_sha256"] != _sha(args.manifest)
                   for result in (reference, calibrated))):
        raise ValueError("GPU or sealed generated-program cohort changed")
    coverage = json.loads(args.coverage.read_text())
    if (coverage["manifest_sha256"] != _sha(args.manifest)
            or coverage["total"] != 50 or coverage["supported"] != 0):
        raise ValueError("released student coverage differs from recorded zero-of-50")
    policy = json.loads((args.calibrated / "v511_policy.json").read_text())
    events = [json.loads(line) for line in (args.calibrated / "events.jsonl").read_text().splitlines()]
    decisions = Counter(row["decision"]["reason"] for row in events
                        if row["kind"] == "v511_admission")
    if (policy["trusted_reservations_supplied"] is not True
            or sum(decisions.values()) != 50 or decisions["source_bound_fit"] == 0):
        raise ValueError("source-bound placement was not actually used")

    best: list[float | None] = []
    improvements: list[tuple[int, float]] = []
    observed = 0
    current = math.inf
    for row in calibrated["candidates"]:
        values = [float(value) for value in RMSE.findall(
            (args.calibrated / row["stdout"]).read_text(errors="replace"))]
        if values:
            observed += 1
            value = values[-1]
            if math.isfinite(value) and value < current:
                current = value
                improvements.append((row["step"], value))
        best.append(current if math.isfinite(current) else None)
    if (not improvements or any(a is not None and b is not None and b > a
                                for a, b in zip(best, best[1:]))):
        raise ValueError("no reported local metric or best metric is not monotone")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    out = args.output_dir
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("report destination is not fresh")
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.fromtimestamp(started_wall, timezone.utc).strftime("%Y-%m-%d_%H:%M:%S")
    pdf = out / f"{TITLE}_{stamp}.pdf"
    first = min(row["started_monotonic"] for row in calibrated["candidates"])
    fig, axes = plt.subplots(2, 1, figsize=(12, 10), gridspec_kw={"height_ratios": [3, 2]})
    ax = axes[0]
    for row in calibrated["candidates"]:
        color = "#2274b5" if row["exit_code"] == 0 and not row["timed_out"] else "#c7393b"
        ax.barh(row["step"], row["elapsed_seconds"] / 60,
                left=(row["started_monotonic"] - first) / 60,
                height=0.73, color=color, linewidth=0)
    ax.invert_yaxis()
    ax.set_xlim(left=0)
    ax.set_yticks(range(1, 51, 5))
    ax.set_xlabel("Minutes from first candidate start")
    ax.set_ylabel("Executed node")
    ax.set_title(f"Gantt Chart for {TITLE}", fontsize=10)
    ax.legend(handles=[Patch(color="#2274b5", label="Completed"),
                       Patch(color="#c7393b", label="Buggy / timed out")], loc="upper right")
    ax.grid(axis="x", alpha=0.22)
    ax = axes[1]
    x = [index for index, value in enumerate(best, 1) if value is not None]
    y = [value for value in best if value is not None]
    ax.plot(x, y, color="#2274b5", linewidth=2, label="Best reported local RMSE")
    ax.scatter([step for step, _ in improvements], [value for _, value in improvements],
               color="#c7393b", s=32, zorder=3, label="Improvement")
    ax.set_xlim(1, 50)
    ax.set_xlabel("Executed node")
    ax.set_ylabel("Reported local RMSE (lower is better)")
    ax.set_title(f"Metric-Node Graph (Best Root Mean Squared Error:{current:.4f})", fontsize=10)
    ax.legend(loc="upper right")
    ax.grid(alpha=0.22)

    reference_minutes = reference["makespan_seconds"] / 60
    calibrated_minutes = calibrated["makespan_seconds"] / 60
    saved_percent = (reference_minutes - calibrated_minutes) / reference_minutes * 100
    successes = {name: sum(row["exit_code"] == 0 and not row["timed_out"]
                           for row in result["candidates"])
                 for name, result in (("reference", reference), ("calibrated", calibrated))}
    timeouts = {name: sum(row["timed_out"] for row in result["candidates"])
                for name, result in (("reference", reference), ("calibrated", calibrated))}
    fig.suptitle("A10G fixed DeepSeek-code scheduler replay: source-bound calibration",
                 fontsize=14, fontweight="bold")
    fig.text(0.5, 0.045,
             f"Same 50 source programs | parallel reference {reference_minutes:.2f} min | "
             f"calibrated v5.1.1 {calibrated_minutes:.2f} min | time saved {saved_percent:+.1f}%",
             ha="center", fontsize=9)
    fig.text(0.5, 0.030,
             f"Successful evaluations: reference {successes['reference']}/50, "
             f"calibrated {successes['calibrated']}/50 | timeouts: "
             f"reference {timeouts['reference']}, calibrated {timeouts['calibrated']}",
             ha="center", fontsize=8)
    fig.text(0.5, 0.015,
             f"Measured same-source reservations: {decisions['source_bound_fit']}/50 admissions. "
             "Released student coverage: 0/50. Local validation splits may differ.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0.03, 0.075, 0.97, 0.96))
    fig.savefig(pdf, format="pdf")
    plt.close(fig)

    audit = {
        "schema": "a10g_v511_source_bound_calibrated_timing_audit_v1",
        "manifest_sha256": _sha(args.manifest),
        "gpu_uuid": calibrated["gpu"]["uuid"],
        "reference_parallel_minutes": reference_minutes,
        "calibrated_minutes": calibrated_minutes,
        "time_saved_percent_vs_reference": saved_percent,
        "successful_evaluations": successes,
        "timeouts": timeouts,
        "calibrated_terminals": len(calibrated["candidates"]),
        "admission_reasons": dict(decisions),
        "reported_local_rmse_count": observed,
        "best_reported_local_rmse": current,
        "metric_limit": "candidate local validation protocols may differ; do not infer quality win",
        "predictor_supported_candidates": coverage["supported"],
        "trained_student_speedup_established": False,
        "scope": "same-code replay using measured source-bound whole-program reservations; no new DeepSeek calls",
        "pdf_sha256": _sha(pdf),
    }
    audit_path = out / f"{TITLE}_{stamp}.json"
    audit_path.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"pdf": str(pdf), "audit": str(audit_path), **audit}, sort_keys=True))


if __name__ == "__main__":
    main()
