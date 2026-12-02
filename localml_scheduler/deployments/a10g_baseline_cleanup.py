"""Remove one completed A10G1 Baseline run after its verified local handoff.

The default is a dry run. Execute only after the report PDF has been visually
inspected and the host is idle. Shared source, datasets, and services stay put.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

from a10g_baseline_archive import (
    FILTERS,
    KNOWN_HOSTS,
    RECORDS,
    REMOTE_BASE,
    RUN_ID,
    SSH,
    SSH_ARGS,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _local_handoff(run_id: str, report_json: Path, pdf: Path) -> dict:
    archive = RECORDS / run_id
    manifest_path = RECORDS / f"{run_id}.manifest.json"
    if (not archive.is_dir() or archive.is_symlink()
            or not manifest_path.is_file() or manifest_path.is_symlink()):
        raise RuntimeError("completed local archive or manifest is absent")
    manifest = json.loads(manifest_path.read_text())
    if (manifest.get("run_id") != run_id
            or manifest.get("source") != str(REMOTE_BASE / run_id)
            or manifest.get("classification") != "completed_pending_audit"
            or manifest.get("controller_exit_code") != 0
            or manifest.get("evidence_selection", {}).get("docker_start_count") != 50):
        raise RuntimeError("archive manifest does not certify this 50-node run")
    files = manifest.get("files", {})
    links = manifest.get("symlinks", {})
    if (len(files) != manifest.get("selected_file_count")
            or len(links) != manifest.get("selected_symlink_count")):
        raise RuntimeError("manifest inventory count differs")
    for name, item in files.items():
        path = archive / name
        if (not path.is_file() or path.is_symlink()
                or path.stat().st_size != item["bytes"]
                or _sha256(path) != item["sha256"]):
            raise RuntimeError(f"archived evidence differs: {name}")
    for name, target in links.items():
        path = archive / name
        if not path.is_symlink() or str(path.readlink()) != target:
            raise RuntimeError(f"archived symlink differs: {name}")
    if not report_json.is_file() or not pdf.is_file() or pdf.stat().st_size == 0:
        raise RuntimeError("completed report JSON or PDF is absent")
    report = json.loads(report_json.read_text())
    if (report.get("run_id") != run_id or report.get("node_count") != 50
            or report.get("successful_count", -1)
            + report.get("buggy_count", -1) != 50):
        raise RuntimeError("report does not certify 50 audited nodes")
    if report_json.with_suffix(".pdf") != pdf:
        raise RuntimeError("PDF and audit JSON names differ")
    source = f"AWS-A10G-1:{REMOTE_BASE / run_id}/"
    check = subprocess.run(
        ["rsync", "-rcltn", "--prune-empty-dirs", "-e", SSH,
         *FILTERS, "--out-format=%n", source, str(archive) + "/"],
        capture_output=True, text=True, check=True, timeout=600,
    )
    if check.stdout.strip() or check.stderr.strip():
        raise RuntimeError("remote and local selected evidence differ")
    return {
        "manifest_sha256": _sha256(manifest_path),
        "pdf_sha256": _sha256(pdf),
        "selected_files": len(files),
        "selected_symlinks": len(links),
    }


REMOTE_CLEANER = r'''
import base64
import json
from pathlib import Path
import shutil
import subprocess
import sys

run_id = base64.urlsafe_b64decode(sys.argv[1]).decode()
execute = sys.argv[2] == "execute"
base = Path("/mnt/lightning-agent/.cache/fast/source_20261110/.cache")
run_parent = base / "runs"
cache_parent = base / "candidate_model_cache"
run = run_parent / run_id
cache = cache_parent / run_id
controller = "swiftmle-" + run_id

def output(*command):
    return subprocess.check_output(command, text=True, timeout=30).strip()

if any(not p.is_dir() or p.is_symlink() for p in (base, run_parent, cache_parent)):
    raise RuntimeError("pinned parents are absent or symlinks")
for path, parent in ((run, run_parent), (cache, cache_parent)):
    if (not path.is_dir() or path.is_symlink() or path.parent != parent
            or path.resolve() != path):
        raise RuntimeError("run-specific target is absent or unsafe")
if output("docker", "inspect", "--format", "{{.State.Status}} {{.State.ExitCode}}", controller) != "exited 0":
    raise RuntimeError("controller is not naturally exited with code zero")
if output("docker", "ps", "--filter", "label=lightning.node_id", "--format", "{{.ID}}"):
    raise RuntimeError("a candidate container is running")
running = output("docker", "ps", "-q").splitlines()
for container in running:
    description = json.loads(output("docker", "inspect", container))[0]
    for mount in description.get("Mounts", []):
        source = str(mount["Source"])
        if any(source == str(p) or source.startswith(str(p) + "/") for p in (run, cache)):
            raise RuntimeError("a running container mounts a target")
mounts = {line.split()[4].replace("\\040", " ") for line in Path("/proc/self/mountinfo").read_text().splitlines()}
for path in (run, cache):
    if any(mount == str(path) or mount.startswith(str(path) + "/") for mount in mounts):
        raise RuntimeError("a filesystem is mounted inside a target")
for proc in Path("/proc").glob("[0-9]*"):
    try:
        command = (proc / "cmdline").read_bytes().decode(errors="replace")
    except (OSError, PermissionError):
        continue
    if run_id in command:
        raise RuntimeError("a process still refers to the run")
launch = json.loads((run / "launch_state.json").read_text())
if (launch.get("run_id") != run_id or launch.get("host_run") != str(run)
        or launch.get("model_cache") != str(cache)
        or launch.get("controller") != controller):
    raise RuntimeError("launch identity differs from exact targets")
sizes = {"run_bytes": int(output("du", "-sb", str(run)).split()[0]),
         "model_cache_bytes": int(output("du", "-sb", str(cache)).split()[0])}
print(json.dumps({"phase": "guard_passed", "run_id": run_id,
                  "execute": execute, **sizes}, sort_keys=True), flush=True)
if execute:
    if output("nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"):
        raise RuntimeError("GPU compute process is active; wait for idle boundary")
    shutil.rmtree(run)
    shutil.rmtree(cache)
    output("docker", "rm", controller)
    if run.exists() or cache.exists():
        raise RuntimeError("run-specific target remains after cleanup")
    inspected = subprocess.run(
        ["docker", "inspect", controller], stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL, check=False, timeout=30,
    )
    if inspected.returncode == 0:
        raise RuntimeError("stopped controller remains after cleanup")
    print(json.dumps({"phase": "complete", "run_id": run_id, **sizes},
                     sort_keys=True), flush=True)
'''


def cleanup(run_id: str, report_json: Path, pdf: Path, *, execute: bool) -> dict:
    if RUN_ID.fullmatch(run_id) is None or not KNOWN_HOSTS.is_file():
        raise ValueError("invalid run identity or absent pinned host key")
    local = _local_handoff(run_id, report_json, pdf)
    import base64

    encoded = base64.urlsafe_b64encode(run_id.encode()).decode()
    mode = "execute" if execute else "dry-run"
    # Candidate containers write some generated caches as uid 1001 under
    # directories that the SSH account cannot unlink. Use the already verified
    # non-interactive sudo path for both the guard and exact-path deletion.
    command = "sudo -n python3 - " + shlex.quote(encoded) + " " + mode
    result = subprocess.run(
        [*SSH_ARGS, command], input=REMOTE_CLEANER, capture_output=True,
        text=True, timeout=3600,
    )
    if result.returncode:
        lines = result.stderr.strip().splitlines()
        raise RuntimeError("remote cleanup guard failed: "
                           + (lines[-1] if lines else f"exit {result.returncode}"))
    if result.stderr.strip():
        raise RuntimeError(f"remote cleanup reported: {result.stderr.strip()}")
    phases = [json.loads(line) for line in result.stdout.splitlines() if line]
    if not phases or phases[0].get("phase") != "guard_passed":
        raise RuntimeError("remote cleanup guard did not pass")
    if execute and (len(phases) != 2 or phases[1].get("phase") != "complete"):
        raise RuntimeError("remote cleanup did not verify completion")
    return {"local": local, "remote": phases}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--report-json", required=True, type=Path)
    parser.add_argument("--pdf", required=True, type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    print(json.dumps(cleanup(args.run_id, args.report_json, args.pdf,
                             execute=args.execute), sort_keys=True))


if __name__ == "__main__":
    main()
