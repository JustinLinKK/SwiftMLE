"""Verify a completed Cassava archive before the next A10G task starts.

This gate is local and read-only.  The actual launcher must also verify that
the remote controller and every candidate, worker, and transfer are stopped.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from localml_scheduler.benchmark_test.campaign_evidence_archive import (
    make_evidence_receipt_from_manifest,
)
from localml_scheduler.benchmark_test.draw_a10g_run_report import audit_run
from localml_scheduler.benchmark_test.finalize_campaign import _layout
from localml_scheduler.benchmark_test.finalize_cassava_campaign import _override_map


TASK = "cassava-leaf-disease-classification"
PREFIX = {
    "AWS-A10G-1": ("mlevolve", "a10g1", "lightning-a1-cassava-mlevolve-"),
    "AWS-A10G-2": ("mlmaster", "a10g2", "lightning-a2-cassava-mlmaster-"),
}
MODELS = {"deepseek", "gpt6"}


def _read_json(path: Path) -> dict:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"archive evidence is missing or linked: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"archive evidence is not an object: {path}")
    return value


def verify_archive(
    host: str, model: str, controller: str, source: Path, archive: Path,
    records: Path, *, resource_limit_overrides: Path | None = None,
    preflight_inconclusive_overrides: Path | None = None,
    metric_overrides: Path | None = None,
) -> dict:
    """Recompute the 50-node audit, archive checksum, PDF and receipt."""
    if host not in PREFIX or model not in MODELS:
        raise ValueError("unknown predecessor host or model")
    agent, hardware, controller_prefix = PREFIX[host]
    stamp_prefix = f"{controller_prefix}{model}-full-campaign50"
    separator = "_" if host == "AWS-A10G-1" else "-"
    prefix = stamp_prefix + separator
    stamp = controller.removeprefix(prefix)
    if (not controller.startswith(prefix) or len(stamp) != 15 or stamp[8] != "_"
            or not (stamp[:8] + stamp[9:]).isdigit()):
        raise ValueError("Cassava controller identity is invalid")
    expected_source = (
        Path("/mnt/lightning-agent/.cache/freesound-extracted/.lightning-run-storage")
        / ("mlevolve_cassava_full_campaign" if host == "AWS-A10G-1" else
           "mlmaster_cassava_full_campaign")
        / f"cassava_{agent}_{model}_{hardware}_full_campaign50_{stamp}"
    )
    if (source != expected_source or source.is_symlink() or archive.parent != records
            or archive.is_symlink() or not archive.is_dir() or records.is_symlink()
            or not records.is_dir()):
        raise ValueError("Cassava source or local archive location is invalid")

    manifest = _read_json(records / f"{source.name}.manifest.json")
    journal, runtime, results, title = _layout(host, archive, TASK, model)
    audit_path = records / f"{title}.json"
    report_path = records / f"{title}.pdf"
    receipt_path = records / f"{title}.receipt.json"
    if report_path.is_symlink() or not report_path.is_file():
        raise ValueError("Cassava PDF is missing or linked")
    saved_audit = _read_json(audit_path)
    saved_receipt = _read_json(receipt_path)
    audit = audit_run(
        journal, runtime, target=50, results_dir=results,
        direct_db_path=archive / "direct_admission.sqlite", metric_name="accuracy",
        max_parallel_run=3, sqlite_immutable=True,
        resource_limit_overrides=_override_map(resource_limit_overrides),
        preflight_inconclusive_overrides=_override_map(preflight_inconclusive_overrides),
        metric_overrides=_override_map(metric_overrides),
    )
    if audit != saved_audit or audit.get("node_count") != 50 or audit.get("metric_maximize") is not True:
        raise ValueError("Cassava audit is incomplete or differs from the saved audit")
    receipt = make_evidence_receipt_from_manifest(
        controller, manifest, archive, report_path, title, "accuracy",
    )
    if receipt != saved_receipt:
        raise ValueError("Cassava receipt, archive or PDF differs from finalization")
    return {"controller": controller, "nodes": 50, "report": str(report_path),
            "receipt": str(receipt_path), "archive": str(archive)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", choices=tuple(PREFIX), required=True)
    parser.add_argument("--model", choices=tuple(MODELS), required=True)
    parser.add_argument("--controller", required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--resource-limit-overrides", type=Path)
    parser.add_argument("--preflight-inconclusive-overrides", type=Path)
    parser.add_argument("--metric-overrides", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify_archive(
        args.host, args.model, args.controller, args.source, args.archive,
        args.records, resource_limit_overrides=args.resource_limit_overrides,
        preflight_inconclusive_overrides=args.preflight_inconclusive_overrides,
        metric_overrides=args.metric_overrides,
    ), sort_keys=True))


if __name__ == "__main__":
    main()
