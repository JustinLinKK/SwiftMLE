#!/usr/bin/env python3
"""Audit any 50-node Baseline run (MLEvolve or ML-Master, local or Nautilus) and render AGENTS.md PDF."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

TOP_RECORDS = Path("/data3/yufan/SwiftMLE/.cache/records")

TASK_METRICS: dict[str, tuple[str, bool]] = {
    "petfinder-pawpularity-score": ("RMSE", False),
    "cassava-leaf-disease-classification": ("Accuracy", True),
    "uw-madison-gi-tract-image-segmentation": ("Score", True),
    "seti-breakthrough-listen": ("ROC-AUC", True),
    "freesound-audio-tagging-2019": ("LWLRAP", True),
    "google-quest-challenge": ("Spearman", True),
    "chaii-hindi-and-tamil-question-answering": ("Jaccard", True),
    "detecting-insults-in-social-commentary": ("AUC", True),
}


def parse_time(s: str) -> datetime:
    cleaned = re.sub(r"\.(\d{6})\d+", r".\1", s.strip())
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def find_journal(run_dir: Path) -> Path:
    cands = list((run_dir / "logs").rglob("journal.json"))
    if not cands:
        raise FileNotFoundError(f"No journal.json under {run_dir / 'logs'}")
    return max(cands, key=lambda p: p.stat().st_size)


def load_docker_spans(docker_events_path: Path, valid_ids: set[str]) -> tuple[dict[str, float], dict[str, tuple[float, str | None]]]:
    starts: dict[str, float] = {}
    dies: dict[str, tuple[float, str | None]] = {}
    if not docker_events_path.exists():
        return starts, dies
    for line in docker_events_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        attrs = row.get("Actor", {}).get("Attributes", {})
        nid = attrs.get("lightning.node_id")
        if not nid or nid not in valid_ids:
            continue
        ts = float(row["timeNano"]) / 1e9 if "timeNano" in row else float(row["time"])
        act = row.get("Action")
        if act == "start":
            starts[nid] = min(ts, starts.get(nid, ts))
        elif act == "die":
            if nid not in dies or ts > dies[nid][0]:
                dies[nid] = (ts, attrs.get("exitCode"))
    return starts, dies


def is_better(val: float, cur: float | None, maximize: bool) -> bool:
    if cur is None:
        return True
    return (val > cur) if maximize else (val < cur)


def compute_metric_time_area(rows: list[dict], maximize: bool) -> dict:
    ordered = sorted(rows, key=lambda r: r["end_min"])
    scored = [r for r in ordered if r["successful"] and r["score"] is not None]
    if not scored:
        return {"first_success_min": None, "last_terminal_min": ordered[-1]["end_min"] if ordered else 0.0, "area_from_first_success": None, "improvements": []}
    first_min = scored[0]["end_min"]
    best: float | None = None
    prev_t: float | None = None
    area = 0.0
    improvements = []
    for r in ordered:
        t = r["end_min"]
        if best is not None and prev_t is not None and t > prev_t:
            area += best * (t - prev_t)
        if r["successful"] and r["score"] is not None:
            sc = r["score"]
            if is_better(sc, best, maximize):
                best = sc
                improvements.append({"step": r["step"], "node_id": r["node_id"], "end_min": round(t, 4), "score": sc})
            prev_t = t if prev_t is None else max(prev_t, t)
        elif prev_t is not None:
            prev_t = max(prev_t, t)
    last_min = ordered[-1]["end_min"]
    if best is not None and prev_t is not None and last_min > prev_t:
        area += best * (last_min - prev_t)
    span = max(1e-9, last_min - first_min)
    return {
        "first_success_min": round(first_min, 4),
        "last_terminal_min": round(last_min, 4),
        "active_span_min": round(span, 4),
        "area_from_first_success": round(area, 4),
        "time_weighted_avg_from_first_success": round(area / span, 5),
        "improvements": improvements,
    }


def audit_run(run_dir: Path) -> tuple[list[dict], dict]:
    launch = json.loads((run_dir / "launch_state.json").read_text(encoding="utf-8"))
    task_id = launch["task"]
    metric_name, default_max = TASK_METRICS[task_id]

    journal_raw = json.loads(find_journal(run_dir).read_text(encoding="utf-8"))
    raw_nodes = journal_raw.get("nodes", journal_raw) if isinstance(journal_raw, dict) else journal_raw
    exec_nodes = [n for n in raw_nodes if n.get("stage") != "root" and (n.get("step", 0) > 0 or n.get("exec_time") is not None)]
    exec_nodes.sort(key=lambda n: int(n["step"]))
    exec_nodes = exec_nodes[:50]
    valid_ids = {n["id"] for n in exec_nodes}

    events_path = run_dir / "events.jsonl"
    ev_start: dict[str, float] = {}
    ev_fin: dict[str, float] = {}
    if events_path.exists():
        for line in events_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            nid = r.get("node_id")
            if nid not in valid_ids:
                continue
            ts = parse_time(r["created_at"]).timestamp()
            if r["event_type"] == "candidate_started":
                ev_start[nid] = ts
            elif r["event_type"] == "candidate_finished":
                ev_fin[nid] = ts

    dk_start, dk_die = load_docker_spans(run_dir / "docker_events.jsonl", valid_ids)

    ctrl_start_ts = parse_time(launch["started_utc"]).timestamp()
    all_t0 = []
    for n in exec_nodes:
        nid = n["id"]
        st = ev_start.get(nid) or dk_start.get(nid) or float(n["ctime"])
        all_t0.append(st)
    t0 = min(ctrl_start_ts, min(all_t0)) if all_t0 else ctrl_start_ts

    maximize = default_max
    for n in exec_nodes:
        m = n.get("metric")
        if isinstance(m, dict) and m.get("maximize") is not None:
            maximize = bool(m["maximize"])
            break

    rows = []
    for idx, n in enumerate(exec_nodes, start=1):
        nid = n["id"]
        st = dk_start.get(nid) or ev_start.get(nid) or float(n["ctime"])
        et = (dk_die[nid][0] if nid in dk_die else None) or ev_fin.get(nid) or (st + float(n.get("exec_time") or 0.0))
        m = n.get("metric") or {}
        val = float(m["value"]) if isinstance(m, dict) and m.get("value") is not None else None
        buggy = bool(n.get("is_buggy")) or val is None
        rows.append({
            "step": idx,
            "raw_step": int(n["step"]),
            "node_id": nid,
            "stage": n.get("stage"),
            "start_min": max(0.0, (st - t0) / 60.0),
            "end_min": max(0.0, (et - t0) / 60.0),
            "exec_min": max(0.0, (et - st) / 60.0),
            "queue_min": 0.0,
            "release_min": max(0.0, (st - t0) / 60.0),
            "successful": not buggy,
            "score": None if buggy else val,
        })

    scored = [r["score"] for r in rows if r["successful"] and r["score"] is not None]
    best_val = (max(scored) if maximize else min(scored)) if scored else None
    mt = compute_metric_time_area(rows, maximize=maximize)
    mt_end_min = max((r["end_min"] for r in rows), default=0.0)
    wall_min = mt_end_min
    if launch.get("finished_utc"):
        wall_min = max(mt_end_min, (parse_time(launch["finished_utc"]).timestamp() - t0) / 60.0)

    raw_hw = str(launch.get("hardware", "A100"))
    if "A10G" in raw_hw.upper():
        hw_tag = "A10G"
    elif "A100" in raw_hw.upper():
        hw_tag = "A100"
    elif "A10" in raw_hw.upper():
        hw_tag = "A10"
    else:
        hw_tag = raw_hw

    audit = {
        "run_id": launch["run_id"],
        "task": task_id,
        "hardware": hw_tag,
        "hardware_raw": raw_hw,
        "agent": launch["agent"],
        "model_display": launch.get("model_display", "Deepseek-V4.1-Flash(Medium)"),
        "method": launch.get("method", "Baseline"),
        "metric": metric_name,
        "maximize": maximize,
        "started_utc": launch["started_utc"],
        "finished_utc": launch.get("finished_utc"),
        "node_count": len(rows),
        "successful_count": sum(1 for r in rows if r["successful"]),
        "buggy_count": sum(1 for r in rows if not r["successful"]),
        "best_score": best_val,
        "makespan_min": round(wall_min, 3),
        "last_node_min": round(mt_end_min, 3),
        "metric_time": mt,
    }
    return rows, audit


def render_pdf(rows: list[dict], audit: dict, pdf_path: Path) -> None:
    n_nodes = max(len(rows), 50)
    title_base = f"{audit['task']}_{audit['hardware']}_{audit['agent']}_{audit['model_display']}_{audit['method']}"
    fig, (gantt, metric) = plt.subplots(
        2, 1, figsize=(14.5, 10.5), gridspec_kw={"height_ratios": [2.4, 1.05]}, constrained_layout=True,
    )

    for r in rows:
        y = (n_nodes + 1) - r["step"]
        gantt.barh(
            y, max(r["exec_min"], 0.05), left=r["start_min"],
            color="#2563eb" if r["successful"] else "#dc2626", height=0.76, linewidth=0,
        )

    yticks = [n_nodes] + [y for y in range(n_nodes - 5, 0, -5)] + [1]
    yticks = sorted(set(yticks), reverse=True)
    ylabels = [str((n_nodes + 1) - y) for y in yticks]
    gantt.set_yticks(yticks, ylabels)
    gantt.set_ylim(0.2, n_nodes + 0.8)
    gantt.set_ylabel(f"Nodes in order (Step 1..{n_nodes})")
    gantt.set_xlabel("Time (in min)")
    gantt.set_title(f"Gantt Chart for {title_base}", fontsize=11.5, fontweight="bold")
    gantt.legend(
        handles=[
            Patch(color="#2563eb", label="Successful"),
            Patch(color="#dc2626", label="Buggy"),
            Patch(color="#9ca3af", label="Queued"),
        ],
        loc="upper right", ncol=3, frameon=True,
    )
    gantt.grid(axis="x", alpha=0.22)

    ordered = sorted(rows, key=lambda x: x["end_min"])
    running_best: list[float] = []
    imp_x: list[int] = []
    imp_y: list[float] = []
    cur_best: float | None = None
    maximize = bool(audit["maximize"])
    for idx, r in enumerate(ordered, start=1):
        sc = r["score"]
        if r["successful"] and sc is not None and is_better(sc, cur_best, maximize):
            cur_best = sc
            imp_x.append(idx)
            imp_y.append(cur_best)
        running_best.append(cur_best if cur_best is not None else float("nan"))

    xs = [i for i, v in enumerate(running_best, start=1) if v == v]
    ys = [v for v in running_best if v == v]
    mname = audit["metric"]
    metric.step(xs, ys, where="post", color="#2563eb", linewidth=1.8, label=f"Best {mname} (monotonic)")
    metric.scatter(imp_x, imp_y, color="#dc2626", s=28, zorder=4, label="Improvement node")
    metric.set_xlim(0.5, n_nodes + 0.5)
    metric.set_xticks(list(range(1, n_nodes + 1, 5)) + [n_nodes])
    metric.set_xlabel(f"Completed Node Index (chronological order, 1..{n_nodes})")
    direction = "higher is better" if maximize else "lower is better"
    metric.set_ylabel(f"Best {mname} ({direction})")
    best_str = f"{audit['best_score']:.5f}" if audit["best_score"] is not None else "N/A"
    metric.set_title(f"Metric-Node Graph (Best {mname}:{best_str})", fontsize=11.5, fontweight="bold")
    metric.grid(alpha=0.22)
    metric.legend(loc="lower right" if maximize else "upper right", frameon=True)

    fig.savefig(pdf_path, format="pdf", dpi=180, metadata={"Title": title_base})
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()

    rows, audit = audit_run(args.run_dir)
    dt_tag = parse_time(audit["started_utc"]).strftime("%Y-%m-%d:%H:%M")
    pdf_name = f"{audit['task']}_{audit['hardware']}_{audit['agent']}_{audit['model_display']}_{audit['method']}_{dt_tag}.pdf"

    for out_dir in (args.run_dir, TOP_RECORDS):
        out_dir.mkdir(parents=True, exist_ok=True)
        render_pdf(rows, audit, out_dir / pdf_name)
    (args.run_dir / "audit_50.json").write_text(json.dumps({"summary": audit, "nodes": rows}, indent=2) + "\n")
    print(json.dumps({"pdf": str(TOP_RECORDS / pdf_name), "audit": audit}, indent=2))


if __name__ == "__main__":
    main()
