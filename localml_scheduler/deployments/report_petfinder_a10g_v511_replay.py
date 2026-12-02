"""Audit and chart the same-source A10G fixed-code scheduler comparison."""

from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import argparse
import json
import math
import re


RMSE = re.compile(
    r"(?i)(?:validation|val(?:idation)?)\s*(?:rmse|root mean squared error)\s*[:=]\s*"
    r"([0-9]+(?:\.[0-9]+)?)"
)
TITLE = "petfinder-pawpularity-score_A10G_ML-Master_Deepseek-V4.1-Flash(Medium)_SwiftMLE"
COVERAGE = (Path(__file__).resolve().parents[2] / "records"
            / "2026-11-19-v511-a10g-petfinder-predictor-coverage.json")


def _sha(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _load(root: Path, arm: str, source: dict[str, str]) -> tuple[dict, list[dict], float]:
    result = json.loads((root / "result.json").read_text())
    events = [json.loads(line) for line in (root / "events.jsonl").read_text().splitlines()]
    starts = [row for row in events if row["kind"] == "candidate_started"]
    ends = [row for row in events if row["kind"] == "candidate_finished"]
    candidates = result["candidates"]
    if (result["arm"] != arm or not (len(starts) == len(ends) == len(candidates))):
        raise ValueError(f"{arm}: run identity or event count mismatch")
    if len(starts) != 50 or len({row["node_id"] for row in starts}) != 50:
        raise ValueError(f"{arm}: exactly 50 distinct starts required")
    if ({row["node_id"] for row in starts} != {row["node_id"] for row in ends}
            or {row["node_id"] for row in ends} != {row["node_id"] for row in candidates}):
        raise ValueError(f"{arm}: starts and terminals differ")
    if [row["step"] for row in candidates] != list(range(1, 51)):
        raise ValueError(f"{arm}: candidate steps are not 1..50")
    if any(row["source_sha256"] != source[row["node_id"]] for row in candidates):
        raise ValueError(f"{arm}: candidate source differs from sealed manifest")
    if any(row["elapsed_seconds"] <= 0 or row["ended_monotonic"] < row["started_monotonic"]
           for row in candidates):
        raise ValueError(f"{arm}: invalid candidate timing")
    if not math.isfinite(result["makespan_seconds"]) or result["makespan_seconds"] <= 0:
        raise ValueError(f"{arm}: invalid makespan")
    return result, starts, min(row["wall_unix"] for row in starts)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--serial", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--v511", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--coverage", type=Path, default=COVERAGE)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    rows = manifest["agents"]["mlmaster"]
    source = {row["node_id"]: row["sha256"] for row in rows}
    if len(rows) != len(source) or len(rows) != 50:
        raise ValueError("sealed source manifest is not exactly 50")
    serial, _, _ = _load(args.serial, "serial", source)
    baseline, _, _ = _load(args.baseline, "baseline", source)
    v511, _, started_wall = _load(args.v511, "v511", source)
    gpu_ids = {result["gpu"]["uuid"] for result in (serial, baseline, v511)}
    if len(gpu_ids) != 1 or any("A10G" not in result["gpu"]["name"]
                                for result in (serial, baseline, v511)):
        raise ValueError("same full A10G identity required")
    if any(result["manifest_sha256"] != _sha(args.manifest)
           for result in (serial, baseline, v511)):
        raise ValueError("replay arms used different source manifests")
    coverage = json.loads(args.coverage.read_text())
    policy = json.loads((args.v511 / "v511_policy.json").read_text())
    if (coverage["manifest_sha256"] != _sha(args.manifest)
            or coverage["total"] != 50 or coverage["supported"] != 0
            or policy["trusted_reservations_supplied"] is not False
            or policy["profiles_supplied"] is not False):
        raise ValueError("the fallback report requires zero verified predictor coverage")

    metrics: list[float | None] = []
    best: list[float | None] = []
    improvements: list[tuple[int, float]] = []
    current = math.inf
    for row in v511["candidates"]:
        log = args.v511 / row["stdout"]
        values = [float(value) for value in RMSE.findall(log.read_text(errors="replace"))]
        value = values[-1] if values else None
        metrics.append(value)
        if value is not None and math.isfinite(value) and value < current:
            current = value
            improvements.append((row["step"], value))
        best.append(current if math.isfinite(current) else None)
    if not improvements or any(a is not None and b is not None and b > a
                               for a, b in zip(best, best[1:])):
        raise ValueError("no measured validation metric or best curve is not monotone")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    stamp = datetime.fromtimestamp(started_wall, timezone.utc).strftime("%Y-%m-%d_%H:%M:%S")
    out = args.output_dir
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("report destination is not fresh")
    out.mkdir(parents=True, exist_ok=True)
    pdf = out / f"{TITLE}_{stamp}.pdf"
    first = min(row["started_monotonic"] for row in v511["candidates"])
    fig, axes = plt.subplots(2, 1, figsize=(12, 10), gridspec_kw={"height_ratios": [3, 2]})
    ax = axes[0]
    for row in v511["candidates"]:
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
    baseline_minutes = baseline["makespan_seconds"] / 60
    v511_minutes = v511["makespan_seconds"] / 60
    saved_percent = (baseline_minutes - v511_minutes) / baseline_minutes * 100
    completed = {
        arm: sum(row["exit_code"] == 0 and not row["timed_out"]
                 for row in result["candidates"])
        for arm, result in (("serial", serial), ("baseline", baseline), ("v511", v511))
    }
    timeouts = {
        arm: sum(row["timed_out"] for row in result["candidates"])
        for arm, result in (("serial", serial), ("baseline", baseline), ("v511", v511))
    }
    fig.suptitle("A10G fixed DeepSeek-code scheduler replay: v5.1.1 solo fallback",
                 fontsize=14, fontweight="bold")
    fig.text(0.5, 0.045,
             f"Same 50 source programs | calibrated parallel reference {baseline_minutes:.2f} min | "
             f"production v5.1.1 {v511_minutes:.2f} min | time saved {saved_percent:+.1f}%",
             ha="center", fontsize=9)
    fig.text(0.5, 0.030,
             f"Successful evaluations: reference {completed['baseline']}/50, "
             f"v5.1.1 {completed['v511']}/50 | timeouts: reference {timeouts['baseline']}, "
             f"v5.1.1 {timeouts['v511']}", ha="center", fontsize=8)
    fig.text(0.5, 0.015,
             "Predictor coverage: 0/50; no trusted whole-script reservations. "
             "Timing is not a predictor speedup. Local validation splits may differ.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0.03, 0.075, 0.97, 0.96))
    fig.savefig(pdf, format="pdf")
    plt.close(fig)

    audit = {
        "schema": "a10g_v511_fixed_deepseek_code_timing_audit_v1",
        "manifest_sha256": _sha(args.manifest), "gpu_uuid": next(iter(gpu_ids)),
        "serial_minutes": serial["makespan_seconds"] / 60,
        "reference_parallel_minutes": baseline_minutes,
        "production_v511_minutes": v511_minutes,
        "time_saved_percent_vs_reference": saved_percent,
        "successful_evaluations": completed,
        "timeouts": timeouts,
        "v511_terminals": len(v511["candidates"]),
        "v511_completed": completed["v511"],
        "reported_local_rmse_count": sum(value is not None for value in metrics),
        "best_reported_local_rmse": current,
        "metric_limit": "candidate local validation protocols may differ; do not infer quality win",
        "predictor_supported_candidates": coverage["supported"],
        "trusted_reservations_supplied": policy["trusted_reservations_supplied"],
        "predictor_speedup_established": False,
        "predictor_limit": "available A10G student has no supported Petfinder candidate and production v5.1.1 supplies no full-script reservations",
        "scope": "same-code replay; no new DeepSeek calls or agent search",
        "pdf_sha256": _sha(pdf),
    }
    audit_path = out / f"{TITLE}_{stamp}.json"
    audit_path.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"pdf": str(pdf), "audit": str(audit_path), **audit}, sort_keys=True))


if __name__ == "__main__":
    main()
