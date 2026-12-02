"""Build an opt-in SETI CPU-check manifest from a labeled public fixture."""

from __future__ import annotations

import ast
import csv
import json
import os
import shutil
import tempfile
from pathlib import Path
from runpy import run_path

import numpy as np

_shared_checks = run_path(str(Path(__file__).with_name("staged_petfinder.py")))
_safely_importable_with_adapter = _shared_checks["_safely_importable_with_adapter"]
_main_guard = _shared_checks["_main_guard"]


def _adapter_exercises_batch_stream(source: str) -> bool:
    """Do not claim a CPU pass while bypassing a real guarded BatchStream loader."""
    tree = ast.parse(source)
    main_bodies = [
        statement for statement in tree.body
        if isinstance(statement, ast.If) and _main_guard(statement.test)
    ]
    real_loader_used = any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "BatchStream"
        for statement in main_bodies for node in ast.walk(statement)
    )
    if not real_loader_used:
        return True
    adapter = next(
        statement for statement in tree.body
        if isinstance(statement, ast.ClassDef) and statement.name == "CandidateAdapter"
    )
    methods = {
        statement.name: statement for statement in adapter.body
        if isinstance(statement, ast.FunctionDef)
    }
    functions = {
        statement.name: statement for statement in tree.body
        if isinstance(statement, ast.FunctionDef)
    }
    visited: set[tuple[str, str]] = set()

    def calls_loader(scope: str, name: str) -> bool:
        key = (scope, name)
        if key in visited:
            return False
        visited.add(key)
        function = (methods if scope == "method" else functions).get(name)
        if function is None:
            return False
        for node in ast.walk(function):
            if not isinstance(node, ast.Call):
                continue
            called = node.func
            if isinstance(called, ast.Name):
                if called.id == "BatchStream" or calls_loader("function", called.id):
                    return True
            elif (
                isinstance(called, ast.Attribute)
                and isinstance(called.value, ast.Name)
                and called.value.id == "self"
                and calls_loader("method", called.attr)
            ):
                return True
        return False

    return calls_loader("method", "build_train_batch")


def _labeled_spectrograms(data_dir: Path) -> list[tuple[dict[str, str], Path]]:
    selected: list[tuple[dict[str, str], Path]] = []
    counts = {"0": 0, "1": 0}
    try:
        with (data_dir / "train_labels.csv").open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != ["id", "target"]:
                return []
            for row in reader:
                identifier = row.get("id", "")
                target = row.get("target", "")
                if (
                    not identifier or not identifier.isalnum()
                    or target not in counts or counts[target] >= 2
                ):
                    continue
                source = data_dir / "train" / identifier[0] / f"{identifier}.npy"
                if not source.is_file() or source.is_symlink() or source.stat().st_size == 0:
                    continue
                array = np.load(source, mmap_mode="r", allow_pickle=False)
                if array.shape != (6, 273, 256) or not np.issubdtype(array.dtype, np.number):
                    continue
                selected.append((row, source))
                counts[target] += 1
                if counts == {"0": 2, "1": 2}:
                    return selected
    except (OSError, ValueError, EOFError):
        return []
    return []


def prepare_seti_manifest(
    candidate_source: Path, node_id: str, data_dir: Path, workspace: Path,
) -> Path | None:
    """Build a bounded real-data fixture only for safely importable adapters."""
    if not node_id or Path(node_id).name != node_id:
        return None
    source = Path(candidate_source).resolve()
    root = Path(workspace).resolve()
    try:
        source.relative_to(root)
        source_text = source.read_text(encoding="utf-8")
        if (
            source.name != "runfile.py"
            or not _safely_importable_with_adapter(source_text)
            or not _adapter_exercises_batch_stream(source_text)
        ):
            return None
    except (ValueError, OSError):
        return None
    fixture = source.parent / "fixture"
    manifest = source.parent / "preflight.yaml"
    if fixture.exists() or manifest.exists():
        return None
    selected = _labeled_spectrograms(Path(data_dir))
    if len(selected) != 4:
        return None
    with tempfile.TemporaryDirectory(prefix="seti-fixture-", dir=source.parent) as temporary:
        prepared = Path(temporary) / "fixture"
        prepared.mkdir()
        with (prepared / "train_labels.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=["id", "target"])
            writer.writeheader()
            for row, original in selected:
                writer.writerow({"id": row["id"], "target": row["target"]})
                destination = prepared / "train" / row["id"][0] / original.name
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(original, destination)
        os.replace(prepared, fixture)
    config = {
        "schema_version": 1,
        "candidate": {"id": node_id, "root": ".", "adapter": "runfile:CandidateAdapter"},
        "task": {
            "name": "seti-breakthrough-listen", "fixture_root": "./fixture",
            "target_dtype": "float32",
        },
        "scenarios": {
            # A forced singleton is only a stress case, not necessarily a
            # reachable batch in the candidate's real training loop. Do not
            # reject GPU admission for a failure on an unproven tail size.
            "train_batch_sizes": [2], "test_last_batch": False,
            "run_validation": True, "input_shapes": {"normal": [6, 273, 256]},
            "fixture": {"spectrogram": [6, 273, 256]},
            "precision": ["fp32"], "cpu_epochs": 2,
        },
        "target": {"profile": "nvidia/a10g_23028mib"},
        "execution": {
            "abstract_timeout_seconds": 20, "cpu_timeout_seconds": 90,
            "maximum_cpu_memory_mb": 6144, "maximum_processes": 64,
            "disable_network": True, "cache": False, "max_workers": 1,
            "cpu_threads": 1, "allow_real_cpu_abstract_fallback": True,
            "shape_reduction": {"mode": "auto", "width_factor": 0.5, "minimum_width": 16},
        },
        "policy": {"mode": "balanced"},
    }
    manifest.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return manifest
