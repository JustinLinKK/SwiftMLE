"""Seal the archived, genuinely executed Petfinder programs for fixed-code replay.

This prepares source evidence only. It does not run a candidate or claim that
replaying code is a fresh agent search campaign.
"""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import re


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / ".cache" / "petfinder_v511_replay_20261106"
ARCHIVES = {
    "mlevolve": ROOT / "records" / "petfinder_a100_mlevolve_deepseek_baseline_20261023_221644",
    "mlmaster": ROOT / "records" / "petfinder_a100_mlmaster_deepseek_baseline_20261026_1705",
}
NODE_ID = re.compile(r"[0-9a-f]{32}\Z")
SENSITIVE_ASSIGNMENT = re.compile(r"(?im)^\s*(?:api_?key|token|password|secret)\s*=")
SENSITIVE_LITERAL = re.compile(r"(?i)(?:bearer\s+[A-Za-z0-9._-]{16,}|(?:sk-|hf_)[A-Za-z0-9]{16,})")


def _sha(data: bytes) -> str:
    return sha256(data).hexdigest()


def _events(path: Path) -> tuple[set[str], set[str]]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    starts = [str(row["node_id"]) for row in rows if row.get("event_type") == "candidate_started"]
    ends = [str(row["node_id"]) for row in rows if row.get("event_type") == "candidate_finished"]
    if len(starts) != 50 or len(ends) != 50 or len(set(starts)) != 50 or set(starts) != set(ends):
        raise ValueError("candidate start/terminal IDs do not match exactly")
    return set(starts), set(ends)


def _agent_rows(agent: str, archive: Path) -> list[dict[str, object]]:
    started, _ = _events(archive / "events.jsonl")
    journal = json.loads((archive / "logs" / "journal.json").read_text())
    nodes = [node for node in journal["nodes"] if str(node.get("id")) in started]
    if len(nodes) != 50 or {str(node["id"]) for node in nodes} != started:
        raise ValueError(f"{agent}: journal and executed event IDs disagree")
    steps = Counter(node.get("step") for node in nodes)
    if steps != Counter(range(1, 51)):
        raise ValueError(f"{agent}: expected exactly one executed code per step 1..50")
    rows = []
    for node in sorted(nodes, key=lambda item: item["step"]):
        node_id = str(node["id"])
        if not NODE_ID.fullmatch(node_id):
            raise ValueError(f"{agent}: invalid node ID")
        code = node.get("code")
        if not isinstance(code, str) or len(code) < 100:
            raise ValueError(f"{agent}: missing generated code for executed node")
        if SENSITIVE_ASSIGNMENT.search(code) or SENSITIVE_LITERAL.search(code):
            raise ValueError(f"{agent}: possible credential in generated code")
        content = code.encode("utf-8")
        source = OUTPUT / "sources" / agent / f"{node['step']:02d}_{node_id}.py"
        source.parent.mkdir(parents=True, exist_ok=True)
        if source.exists() and source.read_bytes() != content:
            raise ValueError(f"{agent}: existing replay source differs")
        if not source.exists():
            source.write_bytes(content)
        rows.append({
            "agent": agent,
            "step": node["step"],
            "node_id": node_id,
            "source": source.relative_to(OUTPUT).as_posix(),
            "sha256": _sha(content),
            "baseline_exec_seconds": node.get("exec_time"),
            "baseline_buggy": bool(node.get("is_buggy")),
        })
    if len({row["sha256"] for row in rows}) != 50:
        raise ValueError(f"{agent}: duplicate source code")
    return rows


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    agents = {agent: _agent_rows(agent, archive) for agent, archive in ARCHIVES.items()}
    manifest = {
        "schema": "petfinder_fixed_generated_replay_v1",
        "purpose": "same-source scheduler-only A100 replay; no agent generation",
        "source_commit": "14b28fe62745a5e6172e675bffa228a96ec34d06",
        "agents": agents,
    }
    encoded = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    destination = OUTPUT / "manifest.json"
    if destination.exists() and destination.read_bytes() != encoded:
        raise ValueError("existing replay manifest differs")
    if not destination.exists():
        destination.write_bytes(encoded)
    print(json.dumps({"manifest": str(destination),
                      "sha256": _sha(encoded),
                      "nodes": {agent: len(rows) for agent, rows in agents.items()}}, sort_keys=True))


if __name__ == "__main__":
    main()
