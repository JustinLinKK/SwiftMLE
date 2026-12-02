"""Start the pinned public UW-Madison format service at an idle task boundary.

This validates submission shape only. It does not score private masks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import socket
import subprocess
import time
from urllib.error import URLError
from urllib.request import Request, urlopen


PROJECT = Path("/mnt/lightning-agent")
TASK = "uw-madison-gi-tract-image-segmentation"
IMAGE = "sha256:b41594bf7f7a4c5e6eec896728e2353efaced9d8f831b018294e0dfaff146f51"
SERVICE_SHA256 = "30c9ef914842687646f871df161fe46ab24f2ad099d6b18a1bdeccee31c7cf0d"
SAMPLE_SHA256 = "ea8eb6d97551fe3938e786869b3ec5b26d41d5de587adb6ed432c11829e2fe35"
PORT = 5006


def _pinned_file(path: Path, expected: str) -> Path:
    if path.is_symlink() or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise RuntimeError(f"missing or changed pinned file: {path}")
    return path


def build_args(name: str, service: Path, sample: Path) -> list[str]:
    if not name.startswith("lightning-uw-format-campaign-") or not name.replace("-", "").replace("_", "").isalnum():
        raise ValueError("invalid run-scoped service name")
    return [
        "docker", "run", "-d", "--name", name,
        "--label", "owner=yufanwang", "--label", f"lightning.task={TASK}",
        "--label", "lightning.role=public-format-service",
        "--network", "host", "--read-only", "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges", "--memory", "256m", "--cpus", "1",
        "--pids-limit", "32", "--user", "1000:1000",
        "--mount", f"type=bind,src={service},dst=/service/uw_format_server.py,readonly",
        "--mount", f"type=bind,src={sample},dst=/inputs/sample_submission.csv,readonly",
        "--env", "UW_MADISON_SAMPLE_SUBMISSION=/inputs/sample_submission.csv",
        "--env", f"UW_MADISON_FORMAT_PORT={PORT}",
        "--entrypoint", "python", IMAGE, "/service/uw_format_server.py",
    ]


def verify_service(sample: bytes) -> None:
    base = f"http://127.0.0.1:{PORT}"
    with urlopen(base + "/health", timeout=5) as response:
        if response.status != 200 or json.load(response).get("status") != "running":
            raise RuntimeError("UW format service health failed")
    boundary = "lightning-uw-campaign-check"
    body = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="sample_submission.csv"\r\n'
        'Content-Type: text/csv\r\n\r\n'
    ).encode() + sample + f"\r\n--{boundary}--\r\n".encode()
    request = Request(
        base + "/validate", data=body, method="POST",
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}", "exp-id": TASK},
    )
    with urlopen(request, timeout=20) as response:
        if response.status != 200 or json.load(response).get("is_valid") is not True:
            raise RuntimeError("UW public sample failed format validation")


def start(stage: Path, dataset: Path, name: str) -> str:
    if stage.is_symlink() or dataset.is_symlink() or stage.resolve() == PROJECT.resolve():
        raise RuntimeError("expected an isolated future source stage and public dataset")
    service = _pinned_file(stage / "localml_scheduler/execution/uw_madison_format_server.py", SERVICE_SHA256)
    sample = _pinned_file(dataset / "sample_submission.csv", SAMPLE_SHA256)
    live = subprocess.check_output(["docker", "ps", "--format", "{{.Names}}"], text=True).splitlines()
    if any("campaign50" in item or item.startswith("lightning-candidate-") for item in live):
        raise RuntimeError("a campaign controller or candidate is still live")
    compute = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True,
    ).strip()
    if compute:
        raise RuntimeError("GPU compute process is still live")
    with socket.socket() as probe:
        try:
            probe.bind(("127.0.0.1", PORT))
        except OSError as error:
            raise RuntimeError("UW format port is already in use") from error
    container_id = subprocess.check_output(build_args(name, service, sample), text=True, timeout=30).strip()
    deadline = time.monotonic() + 30
    while True:
        try:
            verify_service(sample.read_bytes())
            return container_id[:12]
        except (URLError, ConnectionError):
            if time.monotonic() >= deadline:
                raise RuntimeError("UW format service did not become ready; preserve container for inspection") from None
            time.sleep(0.2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    print(json.dumps({"container_id": start(args.stage, args.dataset, args.name), "port": PORT}))


if __name__ == "__main__":
    main()
