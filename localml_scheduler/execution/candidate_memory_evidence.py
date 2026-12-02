"""Host-owned memory observations for one isolated candidate container.

The cgroup limit is an enforced host-memory ceiling. The sampled cgroup and
NVIDIA values are observed lower bounds on peak usage, never guaranteed GPU
reservations for a different generated source.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import subprocess


@dataclass(frozen=True, slots=True)
class CandidateMemorySample:
    cgroup_path: str
    host_peak_bytes: int
    host_limit_bytes: int
    gpu_used_mib: int | None


def read_cgroup_memory(
    pid: int, *, proc_root: Path = Path("/proc"),
    cgroup_root: Path = Path("/sys/fs/cgroup"),
) -> tuple[str, int, int]:
    """Read unified-cgroup peak and enforced limit for a verified container PID."""
    if type(pid) is not int or pid <= 0:
        raise ValueError("invalid candidate process ID")
    rows = (proc_root / str(pid) / "cgroup").read_text().splitlines()
    if len(rows) != 1 or not rows[0].startswith("0::/"):
        raise ValueError("candidate has no unique unified memory cgroup")
    relative = rows[0][4:]
    if not relative or ".." in Path(relative).parts:
        raise ValueError("unsafe candidate cgroup path")
    root = cgroup_root.resolve(strict=True)
    directory = (root / relative).resolve(strict=True)
    if not directory.is_relative_to(root):
        raise ValueError("candidate cgroup escapes memory hierarchy")
    peak = int((directory / "memory.peak").read_text().strip())
    raw_limit = (directory / "memory.max").read_text().strip()
    if not raw_limit.isdecimal():
        raise ValueError("candidate has no finite host-memory limit")
    limit = int(raw_limit)
    if not 0 <= peak <= limit or limit <= 0:
        raise ValueError("invalid candidate cgroup memory sample")
    return relative, peak, limit


def read_gpu_process_memory_mib(pid: int, *, executable: str = "nvidia-smi") -> int | None:
    """Sample one process; absence is unknown, not zero device memory."""
    if type(pid) is not int or pid <= 0:
        raise ValueError("invalid GPU process ID")
    result = subprocess.run(
        [executable, "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader"],
        capture_output=True, text=True, timeout=3, check=True,
    )
    matches = []
    for row in result.stdout.splitlines():
        match = re.fullmatch(r"\s*([0-9]+)\s*,\s*([0-9]+)\s+MiB\s*", row)
        if match and int(match.group(1)) == pid:
            matches.append(int(match.group(2)))
    if len(matches) > 1:
        raise ValueError("duplicate GPU memory process identity")
    return matches[0] if matches else None


class CandidateMemoryEvidence:
    """Accumulate independent host observations for one source and container."""

    def __init__(self, *, node_id: str, source_sha256: str, image_sha256: str):
        if (not re.fullmatch(r"[0-9a-f]{32}", node_id)
                or not re.fullmatch(r"[0-9a-f]{64}", source_sha256)
                or not re.fullmatch(r"sha256:[0-9a-f]{64}", image_sha256)):
            raise ValueError("invalid candidate memory identity")
        self.node_id = node_id
        self.source_sha256 = source_sha256
        self.image_sha256 = image_sha256
        self._cgroup_path: str | None = None
        self._host_limit_bytes: int | None = None
        self._host_peak_bytes = 0
        self._gpu_sampled_peak_mib: int | None = None
        self._samples = 0

    def observe(self, sample: CandidateMemorySample) -> None:
        if (sample.host_limit_bytes <= 0 or sample.host_peak_bytes < 0
                or sample.host_peak_bytes > sample.host_limit_bytes
                or (sample.gpu_used_mib is not None and sample.gpu_used_mib < 0)):
            raise ValueError("invalid host-owned memory sample")
        if self._cgroup_path is not None and (
            sample.cgroup_path != self._cgroup_path
            or sample.host_limit_bytes != self._host_limit_bytes
        ):
            raise ValueError("candidate cgroup identity changed")
        self._cgroup_path = sample.cgroup_path
        self._host_limit_bytes = sample.host_limit_bytes
        self._host_peak_bytes = max(self._host_peak_bytes, sample.host_peak_bytes)
        if sample.gpu_used_mib is not None:
            self._gpu_sampled_peak_mib = max(
                self._gpu_sampled_peak_mib or 0, sample.gpu_used_mib,
            )
        self._samples += 1

    def to_dict(self) -> dict:
        if self._samples == 0 or self._cgroup_path is None:
            raise ValueError("no candidate memory evidence was observed")
        return {
            "schema": "v511_candidate_memory_observation_v1",
            "node_id": self.node_id,
            "source_sha256": self.source_sha256,
            "image_sha256": self.image_sha256,
            "cgroup_path": self._cgroup_path,
            "host_cgroup_peak_bytes_observed": self._host_peak_bytes,
            "host_cgroup_limit_bytes_enforced": self._host_limit_bytes,
            "gpu_process_peak_mib_sampled_lower_bound": self._gpu_sampled_peak_mib,
            "sample_count": self._samples,
            "scope": "one candidate container; GPU observations can miss intersample peaks",
        }

    def write_once(self, path: Path) -> None:
        payload = json.dumps(self.to_dict(), sort_keys=True, allow_nan=False) + "\n"
        path = Path(path)
        if path.exists() or path.is_symlink():
            raise ValueError("candidate memory receipt path already exists")
        with path.open("x", encoding="utf-8") as stream:
            stream.write(payload)


def read_candidate_memory_receipt(
    path: Path, *, node_id: str, source_sha256: str,
    image_sha256: str, operator_envelope_mib: tuple[int, int],
) -> dict:
    """Veto a measured overrun; never turn sampled GPU use into a safe bound."""
    path = Path(path)
    if (not path.is_file() or path.is_symlink() or path.stat().st_size > 4096
            or not isinstance(operator_envelope_mib, tuple)
            or len(operator_envelope_mib) != 2
            or any(type(value) is not int or value <= 0
                   for value in operator_envelope_mib)):
        raise ValueError("candidate memory receipt or operator envelope is unavailable")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(payload, dict)
            or payload.get("schema") != "v511_candidate_memory_observation_v1"
            or payload.get("node_id") != node_id
            or payload.get("source_sha256") != source_sha256
            or payload.get("image_sha256") != image_sha256
            or not isinstance(payload.get("cgroup_path"), str)
            or not payload["cgroup_path"]
            or type(payload.get("sample_count")) is not int
            or payload["sample_count"] <= 0):
        raise ValueError("candidate memory identity is invalid")
    peak = payload.get("host_cgroup_peak_bytes_observed")
    limit = payload.get("host_cgroup_limit_bytes_enforced")
    gpu = payload.get("gpu_process_peak_mib_sampled_lower_bound")
    if (type(peak) is not int or type(limit) is not int
            or not 0 <= peak <= limit
            or type(gpu) is not int or gpu <= 0
            or limit > operator_envelope_mib[1] * 1024 * 1024
            or gpu > operator_envelope_mib[0]):
        raise ValueError("candidate memory observation exceeds or cannot verify operator envelope")
    return payload
