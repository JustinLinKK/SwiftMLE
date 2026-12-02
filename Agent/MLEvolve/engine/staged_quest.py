"""Build an opt-in Google QUEST CPU-check manifest from real public text."""

from __future__ import annotations

import ast
import csv
import json
import math
import os
import tempfile
from pathlib import Path
from runpy import run_path


_safely_importable_with_adapter = run_path(
    str(Path(__file__).with_name("staged_petfinder.py"))
)["_safely_importable_with_adapter"]


def _literal_max_length(tree: ast.Module) -> int | None:
    assignments = [
        item for item in tree.body
        if isinstance(item, ast.Assign)
        and len(item.targets) == 1
        and isinstance(item.targets[0], ast.Name)
        and item.targets[0].id == "MAX_LENGTH"
    ]
    stores = [
        item for item in ast.walk(tree)
        if isinstance(item, ast.Name) and item.id == "MAX_LENGTH"
        and isinstance(item.ctx, ast.Store)
    ]
    if len(assignments) != 1 or len(stores) != 1:
        return None
    value = assignments[0].value
    if not isinstance(value, ast.Constant) or type(value.value) is not int:
        return None
    return value.value if 32 <= value.value <= 2048 else None


def _public_rows(data_dir: Path):
    try:
        with (data_dir / "sample_submission.csv").open(newline="", encoding="utf-8") as stream:
            sample = csv.DictReader(stream)
            sample_fields = sample.fieldnames
            if not sample_fields or sample_fields[0] != "qa_id" or len(sample_fields) < 2:
                return None
            sample_row = next(sample, None)
            if not sample_row or not sample_row.get("qa_id"):
                return None
        targets = sample_fields[1:]
        with (data_dir / "train.csv").open(newline="", encoding="utf-8") as stream:
            train = csv.DictReader(stream)
            train_fields = train.fieldnames
            required = {"qa_id", "question_title", "question_body", "answer", *targets}
            if not train_fields or not required.issubset(train_fields):
                return None
            selected = []
            for row in train:
                if not all(row.get(name) for name in ("qa_id", "question_title", "question_body", "answer")):
                    continue
                try:
                    scores = [float(row[name]) for name in targets]
                except (TypeError, ValueError):
                    continue
                if not all(math.isfinite(score) and 0 <= score <= 1 for score in scores):
                    continue
                selected.append(row)
                if len(selected) == 3:
                    break
            if len(selected) != 3:
                return None
        with (data_dir / "test.csv").open(newline="", encoding="utf-8") as stream:
            test = csv.DictReader(stream)
            test_fields = test.fieldnames
            if not test_fields or not {"qa_id", "question_title", "question_body", "answer"}.issubset(test_fields):
                return None
            test_row = next((row for row in test if row.get("qa_id") == sample_row["qa_id"]), None)
            if test_row is None:
                return None
        return train_fields, selected, test_fields, test_row, sample_fields, sample_row
    except (OSError, csv.Error):
        return None


def prepare_quest_manifest(
    candidate_source: Path, node_id: str, data_dir: Path, workspace: Path,
) -> Path | None:
    """Build a tiny immutable text fixture only for a faithful safe adapter."""
    if not node_id or Path(node_id).name != node_id:
        return None
    source = Path(candidate_source).resolve()
    root = Path(workspace).resolve()
    try:
        source.relative_to(root)
        if source.name != "runfile.py":
            return None
        source_text = source.read_text(encoding="utf-8")
        if not _safely_importable_with_adapter(source_text):
            return None
        max_length = _literal_max_length(ast.parse(source_text))
    except (ValueError, OSError, SyntaxError):
        return None
    if max_length is None:
        return None
    fixture = source.parent / "fixture"
    manifest = source.parent / "preflight.yaml"
    if fixture.exists() or manifest.exists():
        return None
    rows = _public_rows(Path(data_dir))
    if rows is None:
        return None
    train_fields, train_rows, test_fields, test_row, sample_fields, sample_row = rows
    with tempfile.TemporaryDirectory(prefix="quest-fixture-", dir=source.parent) as temporary:
        prepared = Path(temporary) / "fixture"
        prepared.mkdir()
        for filename, fields, records in (
            ("train.csv", train_fields, train_rows),
            ("test.csv", test_fields, [test_row]),
            ("sample_submission.csv", sample_fields, [sample_row]),
        ):
            with (prepared / filename).open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(records)
        os.replace(prepared, fixture)
    config = {
        "schema_version": 1,
        "candidate": {"id": node_id, "root": ".", "adapter": "runfile:CandidateAdapter"},
        "task": {
            "name": "google-quest-challenge", "fixture_root": "./fixture",
            "target_dtype": "float32",
        },
        "scenarios": {
            # Only test a singleton tail when the candidate's loop proves it reachable.
            "train_batch_sizes": [2], "test_last_batch": False, "last_batch_size": 1,
            "run_validation": True, "input_shapes": {"normal": [max_length]},
            "fixture": {"text": [max_length]}, "precision": ["fp32"],
            "cpu_epochs": 2,
        },
        "target": {"profile": "nvidia/a10g_23028mib"},
        "execution": {
            "abstract_timeout_seconds": 30, "cpu_timeout_seconds": 180,
            "maximum_cpu_memory_mb": 6144, "maximum_processes": 64,
            "disable_network": True, "cache": False, "max_workers": 1,
            "cpu_threads": 1, "allow_real_cpu_abstract_fallback": True,
            "shape_reduction": {"mode": "auto", "width_factor": 0.5, "minimum_width": 16},
        },
        "policy": {"mode": "balanced"},
    }
    manifest.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return manifest
