"""Copy selected completed A10G1 campaign evidence without model/data caches.

Run only after the controller and candidate runner have naturally finished.
The source remains on AWS; this command never deletes remote files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess


PROJECT = Path(__file__).resolve().parents[2]
KNOWN_HOSTS = PROJECT / ".cache/a10g1_20261110_known_hosts"
REMOTE_BASE = Path("/mnt/lightning-agent/.cache/fast/source_20261110/.cache/runs")
RECORDS = PROJECT / "records"
RUN_ID = re.compile(r"[a-z0-9_-]+_a10g1_(?:mlevolve|mlmaster)_(?:deepseek|gpt6)_baseline50_[0-9]{8}_[0-9]{6}\Z")
SSH = (
    "ssh -T -o RequestTTY=no -o BatchMode=yes -o RemoteCommand=none "
    "-o StrictHostKeyChecking=yes -o LogLevel=ERROR "
    "-o UserKnownHostsFile=" + str(KNOWN_HOSTS)
)
SENSITIVE_NAMES = ("credential", "secret", "token", "password", "api_key",
                   "apikey", "oauth", "private_key")


def _casefold_glob(word: str) -> str:
    return "".join(f"[{char.lower()}{char.upper()}]" if char.isalpha() else char
                   for char in word)


FILTERS = (
    "--exclude=**/" + _casefold_glob("input") + "/**",
    "--exclude=**/[.][Ee][Nn][Vv]*",
    *("--exclude=**/*" + _casefold_glob(word) + "*"
      for word in SENSITIVE_NAMES),
    "--include=*/",
    "--include=*.py", "--include=*.json", "--include=*.jsonl",
    "--include=*.log", "--include=*.yaml", "--include=*.yml",
    "--include=*.md", "--include=*.txt", "--include=*.csv",
    "--include=*.tsv", "--include=*.toml", "--include=*.sh",
    "--exclude=*",
)
SSH_ARGS = (
    "ssh", "-T", "-o", "RequestTTY=no", "-o", "BatchMode=yes",
    "-o", "RemoteCommand=none", "-o", "StrictHostKeyChecking=yes",
    "-o", "LogLevel=ERROR", "-o", f"UserKnownHostsFile={KNOWN_HOSTS}",
    "AWS-A10G-1",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _remote(command: str) -> str:
    result = subprocess.run([*SSH_ARGS, command], check=True, text=True,
                            capture_output=True)
    if result.stderr.strip():
        raise RuntimeError(f"remote guard reported: {result.stderr.strip()}")
    return result.stdout.strip()


def _scan_remote_for_sensitive_text(run_id: str) -> dict:
    """Check selected text on AWS before any bytes are copied to the workstation."""
    script = r'''
from pathlib import Path
import json
import re
import sys

root = Path(sys.argv[1])
extensions = {'.py', '.json', '.jsonl', '.log', '.yaml', '.yml', '.md',
              '.txt', '.csv', '.tsv', '.toml', '.sh'}
patterns = {
    'long_sk_token': re.compile(rb'\bsk-[A-Za-z0-9_-]{20,}\b'),
    'bearer_token': re.compile(rb'(?i)\bBearer\s+[A-Za-z0-9._-]{20,}\b'),
    'key_assignment': re.compile(
        rb'(?i)\b(?:DEEPSEEK_API_KEY|KAGGLE_KEY|OPENAI_API_KEY)\s*[:=]\s*'
        rb'[\x27\x22]?[A-Za-z0-9._-]{20,}'
    ),
    'service_token': re.compile(rb'\b(?:ghp_|gho_|hf_|xox[baprs]-)[A-Za-z0-9_-]{20,}\b'),
}
files = 0
bytes_scanned = 0
matches = []
for path in root.rglob('*'):
    if path.is_symlink() or not path.is_file() or path.suffix.lower() not in extensions:
        continue
    parts = (part.lower() for part in path.relative_to(root).parts)
    if any(part == 'input' or part.startswith('.env') or any(word in part for
           word in ('credential', 'secret', 'token', 'password', 'api_key',
                    'apikey', 'oauth', 'private_key')) for part in parts):
        continue
    files += 1
    bytes_scanned += path.stat().st_size
    with path.open('rb') as stream:
        overlap = b''
        found = set()
        while chunk := stream.read(1 << 20):
            data = overlap + chunk
            found.update(name for name, pattern in patterns.items() if pattern.search(data))
            overlap = data[-128:]
    matches.extend({'path': str(path.relative_to(root)), 'class': name}
                   for name in sorted(found))
print(json.dumps({'files': files, 'bytes': bytes_scanned, 'matches': matches},
                 sort_keys=True))
'''
    command = "python3 - " + shlex.quote(str(REMOTE_BASE / run_id))
    result = subprocess.run([*SSH_ARGS, command], input=script, text=True,
                            capture_output=True, check=True)
    if result.stderr.strip():
        raise RuntimeError(f"remote credential scan failed: {result.stderr.strip()}")
    report = json.loads(result.stdout)
    if report["matches"]:
        classes = sorted({item["class"] for item in report["matches"]})
        raise RuntimeError("selected remote evidence contains credential-like text: "
                           + ", ".join(classes))
    return {"files": report["files"], "bytes": report["bytes"],
            "suspicious_matches": 0}


def _validate_selected_evidence(destination: Path) -> dict:
    """Require the code and traces needed to audit every Docker execution."""
    for name in ("launch_state.json", "runner.log", "events.jsonl",
                 "docker_events.jsonl"):
        if not (destination / name).is_file():
            raise RuntimeError(f"selected archive lacks {name}")
    journals = list((destination / "logs").rglob("journal.json"))
    configs = list((destination / "logs").rglob("config.yaml")) + list(
        (destination / "logs").rglob("config_mcts.yaml"))
    agent_logs = list((destination / "logs").rglob("*.log"))
    if len(journals) != 1 or len(configs) != 1 or not agent_logs:
        raise RuntimeError("selected archive lacks one journal, one config, or agent logs")
    starts: set[str] = set()
    with (destination / "docker_events.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            event = json.loads(line)
            if event.get("Action") == "start":
                node_id = event.get("Actor", {}).get("Attributes", {}).get("lightning.node_id")
                if not node_id:
                    raise RuntimeError("Docker start has no candidate identity")
                starts.add(node_id)
    if not starts:
        raise RuntimeError("selected archive has no Docker-executed candidates")
    sources = {path.parent.name for path in destination.rglob("runfile.py")
               if len(path.parts) >= 3 and path.parts[-3] == "direct_sources"}
    missing_sources = starts - sources
    if missing_sources:
        raise RuntimeError(f"generated code missing for {len(missing_sources)} Docker starts")
    for path in destination.rglob("*"):
        if path.is_file() and path.suffix.lower() in {
            ".pt", ".pth", ".bin", ".npy", ".npz", ".safetensors"
        }:
            raise RuntimeError("selected archive contains model weights or data cache")
    return {"docker_start_count": len(starts),
            "generated_source_count": len(sources),
            "journal": str(journals[0].relative_to(destination)),
            "config": str(configs[0].relative_to(destination))}


def archive(run_id: str, *, resume: bool = False,
            invalid_attempt: bool = False) -> dict:
    if RUN_ID.fullmatch(run_id) is None or not KNOWN_HOSTS.is_file():
        raise ValueError("invalid run identity or absent pinned host key")
    archive_name = run_id + ("_invalid_attempt" if invalid_attempt else "")
    destination = RECORDS / archive_name
    manifest_path = RECORDS / f"{archive_name}.manifest.json"
    if manifest_path.exists() or manifest_path.is_symlink():
        raise ValueError("manifest already exists; preserve the earlier handoff")
    if destination.is_symlink() or (destination.exists() and not resume):
        raise ValueError("archive already exists; pass --resume only for a partial transfer")
    controller = "swiftmle-" + run_id
    state = _remote("docker inspect --format '{{.State.Running}} {{.State.ExitCode}}' "
                    + shlex.quote(controller))
    running, exit_code = state.split()
    if running != "false" or (not invalid_attempt and exit_code != "0"):
        raise RuntimeError(f"controller has not reached the required exit state: {state}")
    if _remote("docker ps --filter label=lightning.node_id --format '{{.ID}}'"):
        raise RuntimeError("a candidate container is still running")
    if _remote("test -d " + shlex.quote(str(REMOTE_BASE / run_id)) + " && echo ready") != "ready":
        raise RuntimeError("remote run root is missing")
    credential_scan = _scan_remote_for_sensitive_text(run_id)
    destination.mkdir(mode=0o770, parents=False, exist_ok=resume)
    source = f"AWS-A10G-1:{REMOTE_BASE / run_id}/"
    options = ["rsync", "-rlt", "--prune-empty-dirs", "-e", SSH, *FILTERS]
    transfer = subprocess.run([*options, source, str(destination) + "/"],
                              check=True, text=True, capture_output=True)
    if transfer.stderr.strip():
        raise RuntimeError(f"rsync reported: {transfer.stderr.strip()}")
    verify = subprocess.run(["rsync", "-rcltn", "--prune-empty-dirs", "-e", SSH,
                             *FILTERS, "--out-format=%n", source,
                             str(destination) + "/"],
                            check=True, text=True, capture_output=True)
    if verify.stdout.strip():
        raise RuntimeError("remote and local selected evidence differ after transfer")
    if verify.stderr.strip():
        raise RuntimeError(f"rsync verification reported: {verify.stderr.strip()}")
    evidence_selection = _validate_selected_evidence(destination)
    files = sorted(path for path in destination.rglob("*")
                   if path.is_file() and not path.is_symlink())
    links = sorted(path for path in destination.rglob("*") if path.is_symlink())
    if not files:
        raise RuntimeError("archive is empty")
    manifest = {
        "run_id": run_id,
        "classification": "invalid_attempt" if invalid_attempt else "completed_pending_audit",
        "controller_exit_code": int(exit_code),
        "source": str(REMOTE_BASE / run_id),
        "selected_file_count": len(files),
        "selected_symlink_count": len(links),
        "selected_bytes": sum(path.stat().st_size for path in files),
        "credential_scan": credential_scan,
        "evidence_selection": evidence_selection,
        "files": {str(path.relative_to(destination)): {"sha256": _sha256(path),
                                                        "bytes": path.stat().st_size}
                  for path in files},
        "symlinks": {str(path.relative_to(destination)): str(path.readlink())
                     for path in links},
    }
    manifest_path.write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n",
                             encoding="utf-8")
    return {"archive": str(destination), "manifest": str(manifest_path),
            "files": manifest["selected_file_count"],
            "bytes": manifest["selected_bytes"],
            "manifest_sha256": _sha256(manifest_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--invalid-attempt", action="store_true",
                        help="archive a terminal run separately without certifying it")
    args = parser.parse_args()
    print(json.dumps(archive(args.run_id, resume=args.resume,
                             invalid_attempt=args.invalid_attempt), sort_keys=True))


if __name__ == "__main__":
    main()
