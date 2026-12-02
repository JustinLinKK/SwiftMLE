"""Prepare a bounded Cassava checker contract from labeled public examples."""
from __future__ import annotations

import ast
import csv
import json
import os
import shutil
import tempfile
from pathlib import Path
from runpy import run_path

_safely_importable_with_adapter = run_path(str(Path(__file__).with_name("staged_petfinder.py")))["_safely_importable_with_adapter"]


def prepare_cassava_manifest(candidate_source: Path, node_id: str, data_dir: Path, workspace: Path) -> Path | None:
    if not node_id or Path(node_id).name != node_id:
        return None
    source = Path(candidate_source).resolve()
    if source.name != "runfile.py" or not source.is_relative_to(Path(workspace).resolve()):
        return None
    try:
        text = source.read_text(encoding="utf-8")
        if not _safely_importable_with_adapter(text):
            return None
        tree = ast.parse(text)
        assignments = [x for x in tree.body if isinstance(x, ast.Assign)
                       and any(isinstance(t, ast.Name) and t.id == "IMG_SIZE" for t in x.targets)]
        stores = [x for x in ast.walk(tree) if isinstance(x, ast.Name)
                  and x.id == "IMG_SIZE" and isinstance(x.ctx, ast.Store)]
        if len(assignments) != 1 or len(stores) != 1:
            return None
        size = assignments[0].value
        if not isinstance(size, ast.Constant) or type(size.value) is not int or not 16 <= size.value <= 1024:
            return None
        with (Path(data_dir) / "train.csv").open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames or not {"image_id", "label"}.issubset(reader.fieldnames):
                return None
            rows = []
            for row in reader:
                name, label = row.get("image_id", ""), row.get("label", "")
                image = Path(data_dir) / "train_images" / name
                if (name and Path(name).name == name and label in {"0", "1", "2", "3", "4"}
                        and image.is_file() and not image.is_symlink() and image.stat().st_size):
                    rows.append((row, image))
                if len(rows) == 2:
                    break
            if len(rows) != 2:
                return None
    except (OSError, SyntaxError, ValueError):
        return None
    fixture, manifest = source.parent / "fixture", source.parent / "preflight.yaml"
    if fixture.exists() or manifest.exists():
        return None
    with tempfile.TemporaryDirectory(prefix="cassava-fixture-", dir=source.parent) as temporary:
        prepared = Path(temporary) / "fixture"
        (prepared / "train_images").mkdir(parents=True)
        with (prepared / "train.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0][0]))
            writer.writeheader()
            for row, image in rows:
                writer.writerow(row)
                shutil.copy2(image, prepared / "train_images" / image.name)
        os.replace(prepared, fixture)
    config = {
        "schema_version": 1,
        "candidate": {"id": node_id, "root": ".", "adapter": "runfile:CandidateAdapter"},
        "task": {"name": "cassava-leaf-disease-classification", "fixture_root": "./fixture", "target_dtype": "int64"},
        "scenarios": {"train_batch_sizes": [2], "test_last_batch": False, "last_batch_size": 1,
                      "run_validation": True, "input_shapes": {"normal": [3, size.value, size.value]},
                      "fixture": {"image": [3, size.value, size.value]}, "precision": ["fp32"], "cpu_epochs": 2},
        "target": {"profile": "nvidia/a10g_23028mib"},
        "execution": {"abstract_timeout_seconds": 20, "cpu_timeout_seconds": 90,
                      "maximum_cpu_memory_mb": 6144, "maximum_processes": 64, "disable_network": True,
                      "cache": False, "max_workers": 1, "cpu_threads": 1,
                      "allow_real_cpu_abstract_fallback": True,
                      "shape_reduction": {"mode": "auto", "width_factor": 0.5, "minimum_width": 16}},
        "policy": {"mode": "balanced"},
    }
    manifest.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return manifest
