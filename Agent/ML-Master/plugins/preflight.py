"""Optional bounded source preflight before ML-Master executes a candidate."""

from __future__ import annotations

import json
import os
from pathlib import Path
from runpy import run_path
from typing import Any

from .paths import MLEVOLVE_ROOT, expose_components


def prepare_petfinder_staged_manifest(
    source: Path, node_id: str, data_dir: Path, workspace: Path,
) -> Path | None:
    """Reuse the bounded Petfinder adapter contract without importing agent packages."""
    builder = MLEVOLVE_ROOT / "engine" / "staged_petfinder.py"
    prepare = run_path(str(builder))["prepare_petfinder_manifest"]
    return prepare(source, node_id, data_dir, workspace)


def prepare_seti_staged_manifest(
    source: Path, node_id: str, data_dir: Path, workspace: Path,
) -> Path | None:
    """Build a real SETI fixture only when the candidate exposes a safe adapter."""
    builder = MLEVOLVE_ROOT / "engine" / "staged_seti.py"
    prepare = run_path(str(builder))["prepare_seti_manifest"]
    return prepare(source, node_id, data_dir, workspace)


def prepare_cassava_staged_manifest(
    source: Path, node_id: str, data_dir: Path, workspace: Path,
) -> Path | None:
    """Build a bounded labeled Cassava fixture for an honest candidate adapter."""
    builder = MLEVOLVE_ROOT / "engine" / "staged_cassava.py"
    return run_path(str(builder))["prepare_cassava_manifest"](source, node_id, data_dir, workspace)


def prepare_uw_madison_staged_manifest(
    source: Path, node_id: str, data_dir: Path, workspace: Path,
) -> Path | None:
    """Build the public-only segmentation fixture for a faithful adapter."""
    builder = MLEVOLVE_ROOT / "engine" / "staged_uw_madison.py"
    return run_path(str(builder))["prepare_uw_madison_manifest"](
        source, node_id, data_dir, workspace)


class PreflightPlugin:
    def __init__(self, workspace: Path, execution_timeout_seconds: int | None = 3600) -> None:
        self.workspace = Path(workspace).resolve()
        self.execution_timeout_seconds = execution_timeout_seconds

    def check(self, code: str, node_id: str) -> dict[str, Any]:
        """Persist a checker report; return its admission decision and path."""
        expose_components()
        from Preflight_checker.preflight import check_source
        from Preflight_checker.plugin import DockerStaticChecker

        node_dir = self.workspace / "working" / "preflight" / str(node_id)
        node_dir.mkdir(parents=True, exist_ok=True)
        checker = (
            DockerStaticChecker(os.environ["LIGHTNING_PREFLIGHT_DOCKER_IMAGE"])
            if os.environ.get("LIGHTNING_PREFLIGHT_DOCKER_IMAGE") else check_source
        )
        memory_gib = os.environ.get("LIGHTNING_CANDIDATE_MEMORY_LIMIT_GIB", "").strip()
        candidate_memory_limit_bytes = None
        if memory_gib:
            candidate_memory_limit_bytes = int(memory_gib) * 1024**3
            if candidate_memory_limit_bytes <= 0:
                raise ValueError("LIGHTNING_CANDIDATE_MEMORY_LIMIT_GIB must be positive")
        report = checker(
            code,
            filename=f"ml-master-node-{node_id}.py",
            execution_timeout_seconds=self.execution_timeout_seconds,
            working_directory=self.workspace,
            candidate_memory_limit_bytes=candidate_memory_limit_bytes,
        )
        report_path = node_dir / "report.json"
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return {**report, "report_path": str(report_path)}
