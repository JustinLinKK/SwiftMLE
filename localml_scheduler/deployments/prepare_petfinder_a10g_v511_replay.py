"""Seal the 50 archived A10G DeepSeek Petfinder ML-Master programs for replay."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import json
import re


ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "records/2026-11-13_native_petfinder_mlmaster_deepseek_recovery50_071721"
OUTPUT = ROOT / ".cache/petfinder_a10g_v511_replay_20261119"
JOURNAL = (ARCHIVE / "logs/petfinder-pawpularity-score_ml-master_50nodes"
           / "petfinder-pawpularity-score_ml-master_50nodes/journal.json")
NODE_ID = re.compile(r"[0-9a-f]{32}\Z")
SENSITIVE = re.compile(r"(?i)(?:bearer\s+[A-Za-z0-9._-]{16,}|(?:sk-|hf_)[A-Za-z0-9]{16,})")


def main() -> None:
    journal = json.loads(JOURNAL.read_text(encoding="utf-8"))
    nodes = [node for node in journal["nodes"] if node.get("step") in range(1, 51)]
    if (len(nodes) != 50 or {node["step"] for node in nodes} != set(range(1, 51))
            or len({node["id"] for node in nodes}) != 50):
        raise ValueError("archive does not contain exactly 50 distinct numbered nodes")
    rows = []
    source_dir = OUTPUT / "sources/mlmaster"
    source_dir.mkdir(parents=True, exist_ok=True)
    for node in sorted(nodes, key=lambda row: row["step"]):
        node_id, code = node["id"], node.get("code")
        if (not NODE_ID.fullmatch(node_id) or not isinstance(code, str)
                or len(code) < 100 or SENSITIVE.search(code)):
            raise ValueError(f"invalid or sensitive code at step {node['step']}")
        source = source_dir / f"{node['step']:02d}_{node_id}.py"
        content = code.encode("utf-8")
        if source.exists() and source.read_bytes() != content:
            raise ValueError("existing source changed")
        source.write_bytes(content)
        rows.append({
            "agent": "mlmaster", "step": node["step"], "node_id": node_id,
            "source": source.relative_to(OUTPUT).as_posix(),
            "sha256": sha256(content).hexdigest(),
            "baseline_exec_seconds": node.get("exec_time"),
            "baseline_buggy": bool(node.get("is_buggy")),
        })
    if len({row["sha256"] for row in rows}) != 50:
        raise ValueError("source code is duplicated")
    manifest = {
        "schema": "petfinder_fixed_generated_replay_v1",
        "purpose": "same-source A10G scheduler-only replay of DeepSeek-generated code",
        "source_commit": "14b28fe62745a5e6172e675bffa228a96ec34d06",
        "baseline_archive": ARCHIVE.name,
        "agents": {"mlmaster": rows},
    }
    target = OUTPUT / "manifest.json"
    encoded = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    if target.exists() and target.read_bytes() != encoded:
        raise ValueError("existing manifest changed")
    target.write_bytes(encoded)
    print(json.dumps({"manifest": str(target), "sha256": sha256(encoded).hexdigest(),
                      "nodes": len(rows)}, sort_keys=True))


if __name__ == "__main__":
    main()
