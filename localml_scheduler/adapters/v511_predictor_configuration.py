"""Select a pinned, project-local A10G student for paired v5.1.1 work."""

from __future__ import annotations

from hashlib import sha256
import os
from pathlib import Path
import re

from ..config import PredictionSettings


def configure_v511_released_predictor(settings, project_root: Path) -> None:
    expected = os.environ.get("LIGHTNING_V511_A10G_STUDENT_SHA256", "").strip()
    if re.fullmatch(r"[0-9a-f]{64}", expected) is None:
        raise ValueError("paired v5.1.1 run requires a pinned A10G student SHA-256")
    project_root = Path(project_root)
    release = project_root / ".cache" / "perfseer-paper-release"
    model = release / "extracted" / "PerfSeer-release-v1" / "checkpoints" / "S_A10G"
    student = model / "student.ts"
    root = project_root.resolve(strict=True)
    for path in (release, model, student):
        if not path.resolve(strict=True).is_relative_to(root):
            raise ValueError("A10G student must stay inside the mounted project")
    if not student.is_file() or sha256(student.read_bytes()).hexdigest() != expected:
        raise ValueError("released A10G student hash differs from the pinned artifact")
    settings.prediction = PredictionSettings(
        mode="ml_predictor", student_release_path=str(release),
        student_model_path=str(model), cpu_threads=1,
    )
