"""Safety gates for source-bound Petfinder A100 replay calibration."""

import json
from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory

import pytest

from localml_scheduler.deployments import run_petfinder_v511_replay as replay


def test_gpu_gate_accepts_full_40gb_and_rejects_mig(monkeypatch):
    def observed(name, total):
        return CompletedProcess([], 0, stdout=f"{name}, GPU-123, 0, {total}\n", stderr="")

    monkeypatch.setattr(replay, "run", lambda *args, **kwargs: observed("NVIDIA A100-PCIE-40GB", 40536))
    assert replay._gpu()["total_mib"] == 40536
    monkeypatch.setattr(replay, "run", lambda *args, **kwargs: observed("NVIDIA A100 MIG 1g.10gb", 10136))
    with pytest.raises(RuntimeError, match="full A100"):
        replay._gpu()


def test_serial_calibration_requires_same_full_gpu_product(monkeypatch):
    rows = [{"node_id": f"node-{index}", "sha256": f"source-{index}"}
            for index in range(50)]
    baseline = {
        "schema": "petfinder_fixed_replay_result_v1",
        "arm": "serial",
        "gpu": {"name": "NVIDIA A100-PCIE-40GB", "uuid": "prior-uuid", "total_mib": 40536},
        "candidates": [
            {"node_id": row["node_id"], "source_sha256": row["sha256"],
             "peak_gpu_mib": 3200, "peak_host_mib": 4200}
            for row in rows
        ],
    }
    cache = Path(__file__).resolve().parents[2] / ".cache"
    cache.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=cache) as temp:
        path = Path(temp) / "serial.json"
        path.write_text(json.dumps(baseline))
        current = {"name": "NVIDIA A100-PCIE-40GB", "uuid": "new-uuid", "total_mib": 40536}
        monkeypatch.setattr(replay, "_gpu", lambda: current)
        gpu, host = replay._reservations(path, rows, "new-uuid")
        assert len(gpu) == len(host) == 50
        assert all(value >= 3200 for value in gpu.values())
        current["total_mib"] = 81251
        with pytest.raises(ValueError, match="same full A100 product"):
            replay._reservations(path, rows, "new-uuid")
        current["total_mib"] = 40536
        baseline["candidates"][0]["source_sha256"] = "changed"
        path.write_text(json.dumps(baseline))
        with pytest.raises(ValueError, match="source or peak mismatch"):
            replay._reservations(path, rows, "new-uuid")
