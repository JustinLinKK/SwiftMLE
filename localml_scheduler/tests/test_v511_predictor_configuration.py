"""The paired v5.1.1 arm must select the pinned separate A10G student."""

from hashlib import sha256

import pytest

from localml_scheduler.config import SchedulerConfig
from localml_scheduler.adapters.v511_predictor_configuration import configure_v511_released_predictor


def test_paired_predictor_selects_only_pinned_project_artifact(tmp_path, monkeypatch):
    release = tmp_path / ".cache" / "perfseer-paper-release"
    model = release / "extracted" / "PerfSeer-release-v1" / "checkpoints" / "S_A10G"
    release.mkdir(parents=True)
    model.mkdir(parents=True)
    student = model / "student.ts"
    student.write_bytes(b"pinned test student")
    settings = SchedulerConfig(runtime_root=tmp_path / "runtime")
    monkeypatch.setenv("LIGHTNING_V511_A10G_STUDENT_SHA256", sha256(student.read_bytes()).hexdigest())
    configure_v511_released_predictor(settings, tmp_path)
    assert settings.prediction.mode == "ml_predictor"
    assert settings.prediction.student_release_path == str(release)
    assert settings.prediction.student_model_path == str(model)

    student.write_bytes(b"different artifact")
    with pytest.raises(ValueError, match="differs"):
        configure_v511_released_predictor(settings, tmp_path)
