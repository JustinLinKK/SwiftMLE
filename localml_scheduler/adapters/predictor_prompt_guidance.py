"""Optional, artifact-derived generation advice for the A10-to-A10G proxy pilot."""

from __future__ import annotations

import json
import re
from pathlib import Path


_MODEL_NAME = re.compile(r"[A-Za-z0-9_.-]+\Z")
_PRECISIONS = {"fp32_ieee", "fp16_amp", "bf16_amp"}
_SCOPES = {
    "timm_backbone_only": "timm",
    "torchvision_backbone_only": "torchvision",
}


def calibration_guidance(path: str | Path | None) -> str | None:
    """Summarize exact supported profiles; never imply a model must be chosen."""
    if not path:
        return None
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict) or (
        payload.get("version"), payload.get("scope")
    ) != (3, "experimental_a10_backbone_proxy_pilot"):
        return None
    profiles = payload.get("profiles")
    if not isinstance(profiles, list) or not 1 <= len(profiles) <= 16:
        return None

    entries: list[str] = []
    has_fast_petfinder_profile = False
    for profile in profiles:
        if not isinstance(profile, dict):
            return None
        names = profile.get("allowed_model_names")
        precisions = profile.get("allowed_precisions")
        scope = _SCOPES.get(profile.get("allowed_scope"))
        batch = profile.get("max_batch")
        side = profile.get("max_side")
        if (
            not isinstance(names, list)
            or not 1 <= len(names) <= 12
            or any(not isinstance(name, str) or not _MODEL_NAME.fullmatch(name)
                   for name in names)
            or not isinstance(precisions, list)
            or not 1 <= len(precisions) <= 3
            or any(precision not in _PRECISIONS for precision in precisions)
            or scope is None
            or type(batch) is not int or batch <= 0
            or type(side) is not int or side <= 0
        ):
            return None
        entries.append(
            f"{scope}: {', '.join(names)}; actual precision "
            f"{', '.join(precisions)}; batch <= {batch}; image side <= {side}"
        )
        has_fast_petfinder_profile |= (
            "efficientnet_b0" in names
        )

    task_advice = (
        " For Petfinder, also consider a frozen pretrained visual backbone: "
        "extract image features once and train a small regression head with "
        "metadata. This can be faster than repeatedly fine-tuning the whole "
        "backbone; select it only when real validation quality is competitive."
        + (
            " For a quick initial design, prefer EfficientNet-B0 frozen features "
            "with metadata and a small PyTorch regression head, then compare "
            "its real validation score before spending time on end-to-end tuning."
            if has_fast_petfinder_profile else ""
        )
        if payload.get("task_key") == "petfinder-pawpularity-score" else ""
    )
    return (
        "For this experimental A10-trained Predictor on A10G, when suitable for "
        "real task validation quality, prefer one of these calibrated "
        "backbone profiles: " + " | ".join(entries) + ". "
        "Use a literal model name and truthful training precision, batch size, "
        "and image size in the real training code; never fake these values or "
        "replace a better-quality model solely to qualify. Other valid models "
        "remain allowed but may run exclusively when no safe memory estimate exists."
        + task_advice
    )
