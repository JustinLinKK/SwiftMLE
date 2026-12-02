"""Input-only A10G student hints for statically recognized candidate backbones.

The student predicts a reconstructed model training step, not the duration or
peak memory of an opaque generated script. These values may rank *trials* but
must never certify whole-script packing or a completion-time improvement.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import threading

from .perfseer_candidate import (
    BackboneSpec,
    PredictionUnavailable,
    PredictionUnsupportedCandidate,
    extract_timm_backbones,
)
from .custom_unet_proxy import extract_trusted_unet_proxy


_ROOT = Path(__file__).resolve().parents[2]
_RELEASE = _ROOT / ".cache" / "a10g_student_release"
_STUDENT_SHA256 = "933802738f7236f64e1309414b7fac1f15d8983365c994d678740183314bf267"
_OUTPUT_KEYS = (
    "train_step_wall_ms", "train_step_gpu_ms", "train_epoch_ms",
    "train_avg_sm_util_percent", "train_avg_vram_mib", "train_peak_vram_mib",
)


class A10GStudentCandidatePredictor:
    """Predict one trusted backbone in a bounded, CPU-only child process."""

    def __init__(self, workspace: Path, *, timeout_seconds: float = 45.0) -> None:
        self.workspace = Path(workspace).resolve()
        self.release_root = _RELEASE
        self.artifact = self.release_root / "selected" / "S_A10G" / "student.ts"
        self.distribution = self.release_root / "distribution"
        self.timeout_seconds = timeout_seconds
        self._capture_lock = threading.Lock()
        self._prediction_cache: dict[tuple[object, ...], dict[str, float | str]] = {}

    def inspect_candidate(self, code: str, node_id: str) -> dict[str, float | str]:
        try:
            specs = extract_timm_backbones(code)
        except SyntaxError as exc:
            raise PredictionUnsupportedCandidate("candidate source is not valid Python") from exc
        proxy = None
        if not specs:
            proxy = extract_trusted_unet_proxy(code)
            if proxy is not None:
                specs = [BackboneSpec(
                    model_name=proxy.model_name,
                    input_shapes=[list(proxy.input_shape)],
                    precision="fp32_ieee",
                    source="statically recognized trusted U-Net proxy",
                    scope="trusted_unet_proxy",
                )]
        if len(specs) != 1:
            raise PredictionUnsupportedCandidate(
                "exactly one statically reconstructable backbone is required"
            )
        spec = specs[0]
        if (
            not re.fullmatch(r"[A-Za-z0-9_.-]{1,120}", spec.model_name)
            or spec.scope not in {
                "timm_backbone_only", "torchvision_backbone_only", "trusted_unet_proxy",
            }
            or len(spec.input_shapes) != 1
            or len(spec.input_shapes[0]) != 4
            or any(type(value) is not int or value < 1 for value in spec.input_shapes[0])
            or math.prod(spec.input_shapes[0]) > 1_500_000
        ):
            raise PredictionUnsupportedCandidate("backbone model or input shape is unsupported")
        if "img_size=" in spec.source or "dynamic_img_size=" in spec.source:
            raise PredictionUnsupportedCandidate("nondefault model factory options are unsupported")
        if spec.precision not in {"fp32", "fp32_ieee", "fp16_amp", "bf16_amp"}:
            raise PredictionUnsupportedCandidate("backbone precision is unsupported")
        if not self.artifact.is_file() or not self.distribution.is_dir():
            raise PredictionUnavailable("A10G student release is missing")
        artifact_hash = hashlib.sha256(self.artifact.read_bytes()).hexdigest()
        if artifact_hash != _STUDENT_SHA256:
            raise PredictionUnavailable("A10G student artifact hash differs from Justin-Linux release")
        request = {
            "hardware": "A10G",
            "model_name": spec.model_name,
            "scope": spec.scope,
            "input_shape": spec.input_shapes[0],
            "precision": spec.precision,
            "features_only": "features_only=True" in spec.source,
            "release_root": str(self.release_root),
        }
        if proxy is not None:
            request["proxy"] = proxy.to_request()
        cache_key = (
            artifact_hash, spec.model_name, spec.scope, tuple(spec.input_shapes[0]),
            spec.precision, request["features_only"],
        )
        with self._capture_lock:
            result = self._prediction_cache.get(cache_key)
            if result is None:
                env = dict(os.environ)
                env.update({
                    "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1",
                })
                try:
                    process = subprocess.run(
                        [sys.executable, "-m", "localml_scheduler.adapters.a10g_student_worker"],
                        input=json.dumps(request), text=True, capture_output=True,
                        timeout=self.timeout_seconds, check=False, env=env,
                        cwd=_ROOT,
                    )
                except subprocess.TimeoutExpired as exc:
                    raise PredictionUnavailable("A10G CPU capture timed out") from exc
                if process.returncode != 0:
                    detail = process.stderr[-500:].strip()
                    raise PredictionUnavailable(f"A10G CPU capture failed: {detail}")
                try:
                    payload = json.loads(process.stdout)
                    if payload.get("hardware") != "A10G" or payload.get("scope") != spec.scope:
                        raise ValueError("A10G prediction identity or scope mismatch")
                    values = {key: float(payload[key]) for key in _OUTPUT_KEYS}
                    if any(not math.isfinite(value) for value in values.values()):
                        raise ValueError("A10G prediction is non-finite")
                    if any(values[key] <= 0 for key in _OUTPUT_KEYS if key != "train_avg_sm_util_percent"):
                        raise ValueError("A10G prediction has a nonpositive time or memory")
                    if not 0 <= values["train_avg_sm_util_percent"] <= 100:
                        raise ValueError("A10G SM utilization lies outside 0-100 percent")
                    if values["train_peak_vram_mib"] < values["train_avg_vram_mib"]:
                        raise ValueError("A10G predicted peak memory is below average memory")
                except (KeyError, TypeError, json.JSONDecodeError) as exc:
                    raise PredictionUnavailable("A10G prediction result is malformed") from exc
                result = {
                    **values, "hardware": "A10G", "scope": spec.scope,
                    "artifact_sha256": artifact_hash,
                }
                self._prediction_cache[cache_key] = result
        safe_id = re.sub(r"[^A-Za-z0-9_-]", "_", str(node_id))
        report_dir = self.workspace / "working" / "predictor"
        report_dir.mkdir(parents=True, exist_ok=True)
        (report_dir / f"a10g_student_{safe_id}.json").write_text(
            json.dumps({"node_id": str(node_id), "model_name": spec.model_name,
                        "input_shape": spec.input_shapes[0], "prediction": result},
                       sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        return result
