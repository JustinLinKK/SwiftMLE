"""Audit an archived, plugin-free Docker campaign and draw its required PDF.

The Docker event stream is the execution witness. Agent start events alone are
insufficient because they precede candidate admission to the GPU queue.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path


def _json_lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip().startswith("{")]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _one_log(root: Path) -> Path:
    # MLEvolve saves under logs/<experiment>/; ML-Master saves at logs/.
    logs = list((root / "logs").rglob("journal.json"))
    if len(logs) != 1:
        raise ValueError(f"expected one saved agent journal, found {len(logs)}")
    return logs[0]


def audit(root: Path, *, expected_image: str, target: int = 50,
          expected_maximize: bool | None = None) -> dict:
    if root.is_symlink() or not root.is_dir():
        raise ValueError("run root is absent or linked")
    state = json.loads((root / "launch_state.json").read_text(encoding="utf-8"))
    if state.get("image_id") != expected_image or state.get("method") != "Baseline":
        raise ValueError("image or method differs from the pinned baseline launch")
    journal = json.loads(_one_log(root).read_text(encoding="utf-8"))
    all_nodes = journal["nodes"]
    by_id = {str(node["id"]): node for node in all_nodes}
    if len(by_id) != len(all_nodes):
        raise ValueError("journal contains duplicate node identities")

    docker_events = _json_lines(root / "docker_events.jsonl")
    docker = {action: [event for event in docker_events if event.get("Action") == action]
              for action in ("start", "die")}
    for action, items in docker.items():
        if len(items) != target:
            raise ValueError(f"Docker {action} count is {len(items)}, expected {target}")
        identities = [item["Actor"]["Attributes"].get("lightning.node_id") for item in items]
        if any(count != 1 for count in Counter(identities).values()):
            raise ValueError(f"Docker {action} has duplicate node identities")
        for item in items:
            if item["Actor"]["Attributes"].get("image") != expected_image:
                raise ValueError(f"Docker {action} used a different image")

    starts = {event["Actor"]["Attributes"]["lightning.node_id"]: event
              for event in docker["start"]}
    deaths = {event["Actor"]["Attributes"]["lightning.node_id"]: event
              for event in docker["die"]}
    if starts.keys() != deaths.keys() or not starts.keys() <= by_id.keys():
        raise ValueError("Docker starts, deaths, and journal nodes do not match")

    agent_events = _json_lines(root / "events.jsonl")
    for event_type in ("candidate_started", "candidate_finished", "candidate_failed"):
        observed = Counter(str(event["node_id"]) for event in agent_events
                           if event.get("event_type") == event_type)
        if any(count != 1 for count in observed.values()):
            raise ValueError(f"duplicate agent {event_type} event")
    agent_starts = {str(event["node_id"]) for event in agent_events
                    if event.get("event_type") == "candidate_started"}
    agent_terminals = {str(event["node_id"]) for event in agent_events
                       if event.get("event_type") in {"candidate_finished", "candidate_failed"}}
    # An agent can announce a candidate before Docker admission. A rejected
    # preflight or interrupted queue wait has no Docker start and is excluded
    # from the 50 executed candidates, while every Docker start still needs a
    # matched agent start and terminal. An extra agent event must not hide a
    # journaled execution that the Docker event stream missed.
    if not starts.keys() <= agent_starts or not starts.keys() <= agent_terminals:
        raise ValueError("Docker execution lacks a matched agent event")
    unstarted_agent_ids = (agent_starts | agent_terminals) - starts.keys()
    if any(by_id.get(node_id, {}).get("exec_time") is not None
           for node_id in unstarted_agent_ids):
        raise ValueError("journaled execution has no Docker start")
    terminal_events = {
        str(event["node_id"]): event for event in agent_events
        if event.get("event_type") in {"candidate_finished", "candidate_failed"}
    }

    rows = []
    direction = set()
    for position, (node_id, start) in enumerate(
        sorted(starts.items(), key=lambda pair: pair[1]["timeNano"]), start=1
    ):
        death = deaths[node_id]
        if start["Actor"]["ID"] != death["Actor"]["ID"]:
            raise ValueError(f"different Docker container died for {node_id}")
        started_ns, ended_ns = int(start["timeNano"]), int(death["timeNano"])
        if ended_ns <= started_ns:
            raise ValueError(f"non-positive Docker execution duration for {node_id}")
        node = by_id[node_id]
        if state["agent"] == "MLEvolve":
            if not node.get("finish_time"):
                raise ValueError(f"MLEvolve journal has no terminal for {node_id}")
        elif state["agent"] == "ML-Master":
            if node.get("exec_time") is None or node.get("_term_out") is None:
                raise ValueError(f"ML-Master journal has no execution result for {node_id}")
        else:
            raise ValueError(f"unknown agent {state['agent']}")
        metric = node.get("metric") or {}
        value = metric.get("value")
        if value is not None:
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"invalid metric for {node_id}")
            direction.add(metric.get("maximize"))
        successful = value is not None and node.get("is_buggy") is False
        rows.append({
            "position": position, "node_id": node_id,
            "docker_container": start["Actor"]["ID"],
            "started_ns": started_ns, "ended_ns": ended_ns,
            "duration_seconds": (ended_ns - started_ns) / 1e9,
            "exit_code": int(death["Actor"]["Attributes"].get("exitCode", -1)),
            "successful": successful, "is_buggy": node.get("is_buggy"),
            "metric": value, "journal_finish_time": node.get("finish_time"),
        })
    if len(direction) > 1 or any(value not in (True, False) for value in direction):
        raise ValueError("journal metric direction is inconsistent")
    if direction and expected_maximize is not None and next(iter(direction)) != expected_maximize:
        raise ValueError("journal metric direction differs from task protocol")
    if not direction and expected_maximize is None:
        raise ValueError("no valid metric; declare the task metric direction")
    maximize = next(iter(direction)) if direction else expected_maximize
    best = None
    best_rows = []
    for row in rows:
        value = row["metric"] if row["successful"] else None
        if value is not None and (best is None or (value > best if maximize else value < best)):
            best = value
            best_rows.append({"position": row["position"], "metric": best,
                              "node_id": row["node_id"]})
    # A metric is observable only once the agent records the candidate terminal.
    # The time integral starts at the first scored result; the preceding interval
    # has no defined best metric and is reported separately rather than set to 0.
    terminal_order = sorted(rows, key=lambda row: datetime.fromisoformat(
        terminal_events[row["node_id"]]["created_at"]))
    observed_best = None
    first_scored_at = None
    previous_at = None
    time_area = 0.0
    for row in terminal_order:
        completed_at = datetime.fromisoformat(
            terminal_events[row["node_id"]]["created_at"])
        if previous_at is not None:
            time_area += observed_best * (completed_at - previous_at).total_seconds() / 60
        value = row["metric"] if row["successful"] else None
        if value is not None and (observed_best is None or
                                  (value > observed_best if maximize else value < observed_best)):
            observed_best = value
            if first_scored_at is None:
                first_scored_at = completed_at
        if observed_best is not None:
            previous_at = completed_at
    last_terminal_at = datetime.fromisoformat(
        terminal_events[terminal_order[-1]["node_id"]]["created_at"])
    first_start_at = datetime.fromtimestamp(min(row["started_ns"] for row in rows) / 1e9,
                                            tz=last_terminal_at.tzinfo)
    scored_horizon = ((last_terminal_at - first_scored_at).total_seconds() / 60
                      if first_scored_at is not None else 0.0)
    return {
        "run_id": state["run_id"], "task": state["task"],
        "agent": state["agent"], "model": state["model"],
        "method": "Baseline", "image_id": expected_image,
        "node_count": len(rows), "successful_count": sum(r["successful"] for r in rows),
        "buggy_count": sum(not r["successful"] for r in rows),
        "unstarted_agent_event_ids": sorted(unstarted_agent_ids),
        "metric_maximize": maximize, "best_metric": best,
        "best_improvements": best_rows, "nodes": rows,
        "best_metric_time_area_from_first_success": (time_area if first_scored_at else None),
        "best_metric_time_horizon_minutes": scored_horizon,
        "minutes_to_first_success": ((first_scored_at - first_start_at).total_seconds() / 60
                                     if first_scored_at else None),
        "source_checksums": {
            name: _sha256(root / name) for name in
            ("launch_state.json", "docker_events.jsonl", "events.jsonl")
        } | {"journal.json": _sha256(_one_log(root))},
    }


def render(audit_data: dict, *, output: Path, metric_name: str,
           hardware: str = "A10G", model_name: str | None = None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    nodes = audit_data["nodes"]
    title = (f'{audit_data["task"]}_{hardware}_{audit_data["agent"]}_'
             f'{model_name or audit_data["model"]}_{audit_data["method"]}')
    earliest = min(row["started_ns"] for row in nodes)
    fig, (gantt, metric_ax) = plt.subplots(
        2, 1, figsize=(14, 10), gridspec_kw={"height_ratios": [2.3, 1]},
        constrained_layout=True,
    )
    fig.patch.set_facecolor("white")
    for row in nodes:
        left = (row["started_ns"] - earliest) / 60e9
        width = row["duration_seconds"] / 60
        gantt.barh(row["position"], width, left=left, height=0.76,
                   color="#2563eb" if row["successful"] else "#dc2626",
                   edgecolor="none")
    gantt.invert_yaxis()
    gantt.set_yticks(range(1, len(nodes) + 1, max(1, len(nodes) // 25)))
    gantt.set_xlabel("Time since first candidate start (minutes)")
    gantt.set_ylabel("Executed node order")
    gantt.set_title(f"Gantt Chart for {title}", fontsize=13, pad=10)
    gantt.grid(axis="x", color="#e5e7eb", linewidth=0.8)
    gantt.set_axisbelow(True)
    from matplotlib.patches import Patch
    gantt.legend(handles=[Patch(color="#2563eb", label="Successful node"),
                          Patch(color="#dc2626", label="Buggy node")], loc="upper right")

    improvements = audit_data["best_improvements"]
    if improvements:
        x = [item["position"] for item in improvements]
        y = [item["metric"] for item in improvements]
        metric_ax.step([*x, len(nodes)], [*y, y[-1]], where="post",
                       color="#2563eb", linewidth=2, label="Best so far")
        metric_ax.scatter(x, y, color="#dc2626", s=36, zorder=3,
                          label="Improvement")
        best_label = f"{audit_data['best_metric']:.5g}"
    else:
        best_label = "N/A"
    metric_ax.set_xlim(1, len(nodes))
    metric_ax.set_xlabel("Executed node order")
    metric_ax.set_ylabel(metric_name)
    metric_ax.grid(color="#e5e7eb", linewidth=0.8)
    metric_ax.set_axisbelow(True)
    metric_ax.set_title(f"Metric-Node Graph (Best {metric_name}:{best_label})",
                        fontsize=13, pad=10)
    if improvements:
        metric_ax.legend(loc="best")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, format="pdf", dpi=180, metadata={
        "Title": title, "Subject": "Docker-verified 50-node baseline campaign",
    })
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--expected-image", required=True)
    parser.add_argument("--target", type=int, default=50)
    parser.add_argument("--metric-name", required=True)
    direction = parser.add_mutually_exclusive_group()
    direction.add_argument("--maximize", action="store_true")
    direction.add_argument("--minimize", action="store_true")
    parser.add_argument("--model-name")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    expected_maximize = True if args.maximize else False if args.minimize else None
    result = audit(args.root, expected_image=args.expected_image, target=args.target,
                   expected_maximize=expected_maximize)
    if args.target != 50:
        raise ValueError("PDF requires the full 50-node campaign")
    render(result, output=args.output, metric_name=args.metric_name,
           model_name=args.model_name)
    audit_path = args.output.with_suffix(".json")
    audit_path.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n",
                          encoding="utf-8")
    print(json.dumps({"pdf": str(args.output), "audit": str(audit_path),
                      "nodes": result["node_count"], "best": result["best_metric"]},
                     sort_keys=True))


if __name__ == "__main__":
    main()
