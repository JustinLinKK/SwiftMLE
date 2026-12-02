"""Prepare a bounded public UW-Madison segmentation fixture for CPU preflight."""

from __future__ import annotations

import ast
import csv
import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from runpy import run_path


_safely_importable_with_adapter = run_path(
    str(Path(__file__).with_name("staged_petfinder.py"))
)["_safely_importable_with_adapter"]
_IDS = ("case77_day20_slice_0002", "case77_day20_slice_0082")
_CLASSES = {"large_bowel", "small_bowel", "stomach"}


def _literal_source_value(tree: ast.AST, variable: str) -> int | None:
    assignments = [node for node in tree.body if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == variable
                           for target in node.targets)]
    stores = [node for node in ast.walk(tree) if isinstance(node, ast.Name)
              and node.id == variable and isinstance(node.ctx, ast.Store)]
    if (len(assignments) != 1 or len(stores) != 1
            or not isinstance(assignments[0].value, ast.Constant)
            or type(assignments[0].value.value) is not int):
        return None
    return assignments[0].value.value


def _image_for_id(data_dir: Path, image_id: str) -> tuple[Path, Path] | None:
    match = re.fullmatch(r"(case\d+)_day(\d+)_slice_(\d+)", image_id)
    if match is None:
        return None
    case, day, slice_number = match.groups()
    scans = Path("train") / case / f"{case}_day{day}" / "scans"
    matches = list((data_dir / scans).glob(f"slice_{slice_number}_*.png"))
    if (len(matches) != 1 or matches[0].is_symlink()
            or not matches[0].is_file() or not matches[0].stat().st_size):
        return None
    return matches[0], scans / matches[0].name


def prepare_uw_madison_manifest(
    candidate_source: Path, node_id: str, data_dir: Path, workspace: Path,
) -> Path | None:
    """Copy one empty and one positive public slice plus their neighbors."""
    if not node_id or Path(node_id).name != node_id:
        return None
    source = Path(candidate_source).resolve()
    data_dir = Path(data_dir)
    if source.name != "runfile.py" or not source.is_relative_to(Path(workspace).resolve()):
        return None
    try:
        text = source.read_text(encoding="utf-8")
        if not _safely_importable_with_adapter(text):
            return None
        tree = ast.parse(text)
        size = _literal_source_value(tree, "IMG_SIZE")
        channels = _literal_source_value(tree, "IN_CHANNELS")
        if size is None or not 32 <= size <= 1024 or channels not in (1, 3):
            return None
        rows: dict[str, dict[str, dict[str, str]]] = {key: {} for key in _IDS}
        with (data_dir / "train.csv").open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != ["id", "class", "segmentation"]:
                return None
            for row in reader:
                image_id = row.get("id", "")
                if image_id in rows:
                    kind = row.get("class", "")
                    if kind not in _CLASSES or kind in rows[image_id]:
                        return None
                    rows[image_id][kind] = row
                if all(set(group) == _CLASSES for group in rows.values()):
                    break
        if not all(set(group) == _CLASSES for group in rows.values()):
            return None
        if (any(row["segmentation"] for row in rows[_IDS[0]].values())
                or not any(row["segmentation"] for row in rows[_IDS[1]].values())):
            return None
        context_ids = []
        for image_id in _IDS:
            prefix, number = image_id.rsplit("_", 1)
            context_ids.extend(f"{prefix}_{int(number) + offset:04d}"
                               for offset in (-1, 0, 1))
        images = [_image_for_id(data_dir, image_id) for image_id in context_ids]
        if any(image is None for image in images):
            return None
    except (OSError, SyntaxError, ValueError):
        return None
    fixture, manifest = source.parent / "fixture", source.parent / "preflight.yaml"
    if fixture.exists() or manifest.exists():
        return None
    with tempfile.TemporaryDirectory(prefix="uw-fixture-", dir=source.parent) as temporary:
        prepared = Path(temporary) / "fixture"
        prepared.mkdir()
        with (prepared / "train.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=["id", "class", "segmentation"])
            writer.writeheader()
            for image_id in _IDS:
                for kind in ("large_bowel", "small_bowel", "stomach"):
                    writer.writerow(rows[image_id][kind])
        for image, relative in images:
            target = prepared / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(image, target)
        os.replace(prepared, fixture)
    config = {
        "schema_version": 1,
        "candidate": {"id": node_id, "root": ".", "adapter": "runfile:CandidateAdapter"},
        "task": {"name": "uw-madison-gi-tract-image-segmentation",
                 "fixture_root": "./fixture"},
        "scenarios": {"train_batch_sizes": [2], "test_last_batch": False,
                      "last_batch_size": 1, "run_validation": True,
                      "input_shapes": {"normal": [channels, size, size]},
                      "fixture": {"image": [channels, size, size]},
                      "precision": ["fp32"], "cpu_epochs": 2},
        "target": {"profile": "nvidia/a10g_23028mib"},
        "execution": {"abstract_timeout_seconds": 20, "cpu_timeout_seconds": 90,
                      "maximum_cpu_memory_mb": 6144, "maximum_processes": 64,
                      "disable_network": True, "cache": False, "max_workers": 1,
                      "cpu_threads": 1, "allow_real_cpu_abstract_fallback": True,
                      "shape_reduction": {"mode": "auto", "width_factor": 0.5,
                                          "minimum_width": 16}},
        "policy": {"mode": "balanced"},
    }
    manifest.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return manifest
