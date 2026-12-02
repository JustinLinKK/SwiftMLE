"""The queued loader probe returns source-bound length without a GPU."""

from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import pytest

from localml_scheduler.adapters.v511_loader_probe import (
    LoaderProbeError, _prepare_working_mountpoint, build_probe_command,
)


SOURCE = '''
class CandidateAdapter:
    def build_training_loader(self):
        return [1, 2, 3]

def main():
    train_loader = CandidateAdapter().build_training_loader()
    TRAIN_EPOCHS = 2
    STEPS_PER_EPOCH = len(train_loader)
    TOTAL_OPTIMIZER_UPDATES = TRAIN_EPOCHS * STEPS_PER_EPOCH
    for epoch in range(TRAIN_EPOCHS):
        for batch in train_loader:
            optimizer.step()
'''


def test_probe_creates_mountpoint_before_read_only_source_bind():
    project = Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory(dir=project / ".cache") as directory:
        source = Path(directory) / "candidate.py"
        source.write_text(SOURCE)
        working = source.parent / "working"
        _prepare_working_mountpoint(source, project)
        assert working.is_dir() and working.stat().st_gid == source.parent.stat().st_gid
        assert working.stat().st_mode & 0o070 == 0o070
        working.rmdir()
        working.symlink_to(source.parent, target_is_directory=True)
        with pytest.raises(LoaderProbeError, match="unsafe type"):
            _prepare_working_mountpoint(source, project)


def test_worker_measures_same_source_loader_without_gpu():
    project = Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory(dir=project / ".cache") as directory:
        source = Path(directory) / "candidate.py"
        source.write_text(SOURCE)
        identity = sha256(source.read_bytes()).hexdigest()
        environment = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1",
                       "PYTHONDONTWRITEBYTECODE": "1"}
        result = subprocess.run(
            [sys.executable, "-m", "localml_scheduler.adapters.v511_loader_probe_worker",
             "--source", str(source), "--source-sha256", identity],
            cwd=project, env=environment, text=True, capture_output=True,
            timeout=20, check=False,
        )
        assert result.returncode == 0, result.stderr
        evidence = json.loads(result.stdout)
        assert evidence["source_sha256"] == identity
        assert evidence["steps_per_epoch"] == 3
        assert evidence["gpu_visible"] is False


def test_builder_requires_fixed_source_and_hides_gpu():
    project = Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory(dir=project / ".cache") as directory:
        root = Path(directory)
        source = root / "candidate.py"
        source.write_text(SOURCE)
        command, expected = build_probe_command(
            source=source, project_root=project, public_data_root=root,
            image="pinned-image", container_name="v511-loader-probe-test",
        )
        assert command[:4] == ["docker", "run", "--rm", "--pull"]
        assert command[command.index("--network") + 1] == "none"
        assert command[command.index("--memory") + 1] == "2g"
        assert command[command.index("--user") + 1] == "1001:1000"
        assert "CUDA_VISIBLE_DEVICES=-1" in command
        assert "NVIDIA_VISIBLE_DEVICES=void" in command
        assert any("dst=/scheduler/localml_scheduler,readonly" in part for part in command)
        assert any(f"src={root},dst=/candidate/input,readonly" in part for part in command)
        assert not any(f"src={project},dst=/scheduler" in part for part in command)
        assert expected["source_sha256"] == sha256(source.read_bytes()).hexdigest()
        source.write_text(SOURCE.replace("CandidateAdapter().build_training_loader()",
                                         "another_loader()"))
        with pytest.raises(LoaderProbeError, match="fixed loader contract"):
            build_probe_command(source=source, project_root=project,
                                public_data_root=root, image="pinned-image",
                                container_name="v511-loader-probe-test")
