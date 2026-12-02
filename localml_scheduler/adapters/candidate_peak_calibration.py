"""Pinned, narrow A10-to-A10G whole-script peak reservations for pilot runs."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from ..domain import ResourceRequirements
from .perfseer_candidate import BackboneSpec, prediction_resource_requirements


class CandidatePeakCalibrator:
    """Reserve memory only for exact backbone profiles with held-out evidence.

    The multiplier is an empirical pilot reservation, not a guaranteed bound
    on arbitrary generated scripts. Unmatched candidates remain exclusive.
    """

    def __init__(
        self, path: Path, *, task_key: str, hardware_key: str,
        agent_key: str, pretrained_artifact: Path,
    ) -> None:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        version = payload.get("version")
        scope = payload.get("scope")
        if (version, scope) not in {
            (1, "empirical_whole_script_peak_transfer"),
            (2, "experimental_a10_backbone_proxy_pilot"),
            (3, "experimental_a10_backbone_proxy_pilot"),
        }:
            raise ValueError("unsupported candidate peak calibration schema or scope")
        for field, expected in (
            ("task_key", task_key), ("hardware_key", hardware_key),
            ("agent_key", agent_key),
        ):
            if payload.get(field) != expected:
                raise ValueError(f"candidate peak calibration {field} does not match")
        actual_sha = hashlib.sha256(Path(pretrained_artifact).read_bytes()).hexdigest()
        if payload.get("pretrained_artifact_sha256") != actual_sha:
            raise ValueError("candidate peak calibration artifact does not match")
        self.transfer_scope = scope
        self._pilot_factor: float | None = None
        self._pilot_names: frozenset[str] = frozenset()
        self._pilot_scope = ""
        self._pilot_precision = ""
        self._pilot_max_batch = 0
        self._pilot_max_side = 0
        self._pilot_profiles: tuple[tuple[frozenset[str], str, frozenset[str], int, int, float], ...] = ()
        if version == 3:
            cohort_count = payload.get("cohort_count")
            observed = payload.get("holdout_max_ratio")
            profiles = payload.get("profiles")
            if (type(cohort_count) is not int or cohort_count < 9
                    or type(observed) not in (int, float)
                    or not math.isfinite(observed) or observed <= 0
                    or not isinstance(profiles, list) or not 1 <= len(profiles) <= 16):
                raise ValueError("experimental A10-to-A10G profile evidence is invalid")
            rules = []
            seen: set[tuple[str, str, str]] = set()
            for profile in profiles:
                if not isinstance(profile, dict):
                    raise ValueError("experimental A10-to-A10G profile is invalid")
                names = profile.get("allowed_model_names")
                scope_name = profile.get("allowed_scope")
                precisions = profile.get("allowed_precisions")
                max_batch = profile.get("max_batch")
                max_side = profile.get("max_side")
                factor = profile.get("factor")
                if (not isinstance(names, list) or not names
                        or any(not isinstance(name, str) or not name for name in names)
                        or len(names) != len(set(names))
                        or scope_name not in {"timm_backbone_only", "torchvision_backbone_only"}
                        or not isinstance(precisions, list) or not precisions
                        or any(precision not in {"fp32_ieee", "fp16_amp", "bf16_amp"}
                               for precision in precisions)
                        or len(precisions) != len(set(precisions))
                        or type(max_batch) is not int or max_batch <= 0
                        or type(max_side) is not int or max_side <= 0
                        or type(factor) not in (int, float)
                        or not math.isfinite(factor) or factor <= observed):
                    raise ValueError("experimental A10-to-A10G profile is invalid")
                keys = {(name, scope_name, precision)
                        for name in names for precision in precisions}
                if keys & seen:
                    raise ValueError("experimental A10-to-A10G profiles overlap")
                seen.update(keys)
                rules.append((frozenset(names), scope_name, frozenset(precisions),
                              max_batch, max_side, float(factor)))
            self._pilot_profiles = tuple(rules)
            self._factors = {}
            return
        if version == 2:
            cohort_count = payload.get("cohort_count")
            observed = payload.get("holdout_max_ratio")
            factor = payload.get("factor")
            names = payload.get("allowed_model_names")
            allowed_scope = payload.get("allowed_scope")
            precision = payload.get("allowed_precision")
            max_batch = payload.get("max_batch")
            max_side = payload.get("max_side")
            if (type(cohort_count) is not int or cohort_count < 9
                    or type(observed) not in (int, float)
                    or type(factor) not in (int, float)
                    or not math.isfinite(observed) or observed <= 0
                    or not math.isfinite(factor) or factor <= observed
                    or not isinstance(names, list) or not names
                    or any(not isinstance(name, str) or not name for name in names)
                    or len(names) != len(set(names))
                    or allowed_scope not in {
                        "timm_backbone_only", "torchvision_backbone_only",
                    }
                    or precision not in {"fp32", "fp16_amp", "bf16_amp"}
                    or type(max_batch) is not int or max_batch <= 0
                    or type(max_side) is not int or max_side <= 0):
                raise ValueError("experimental A10-to-A10G proxy evidence is invalid")
            self._pilot_factor = float(factor)
            self._pilot_names = frozenset(names)
            self._pilot_scope = allowed_scope
            self._pilot_precision = precision
            self._pilot_max_batch = max_batch
            self._pilot_max_side = max_side
            self._factors = {}
            return
        profiles = payload.get("profiles")
        if not isinstance(profiles, list) or not profiles:
            raise ValueError("candidate peak calibration requires exact profiles")
        cohort_count = payload.get("cohort_count")
        cohort_max_ratio = payload.get("holdout_max_ratio")
        if type(cohort_count) is not int or cohort_count < 9:
            raise ValueError("candidate peak calibration lacks an independent cohort")
        if (type(cohort_max_ratio) not in (int, float)
                or not math.isfinite(cohort_max_ratio) or cohort_max_ratio <= 0):
            raise ValueError("candidate peak calibration cohort ratio is invalid")
        self._factors: dict[tuple[str, str, str, tuple[int, ...]], float] = {}
        covered_count = 0
        for profile in profiles:
            if not isinstance(profile, dict):
                raise ValueError("candidate peak calibration profile is invalid")
            shape = profile.get("input_shape")
            if (not isinstance(shape, list) or len(shape) != 4
                    or any(type(value) is not int or value <= 0 for value in shape)):
                raise ValueError("candidate peak calibration shape is invalid")
            factor = float(profile.get("factor", 0))
            observed = float(profile.get("observed_max_ratio", 0))
            observed_count = profile.get("observed_count")
            if (not math.isfinite(factor) or not math.isfinite(observed)
                    or observed <= 0 or factor <= observed
                    or observed > cohort_max_ratio or factor <= cohort_max_ratio
                    or type(observed_count) is not int or observed_count < 3):
                raise ValueError("candidate peak calibration lacks a held-out safety margin")
            covered_count += observed_count
            key = (
                str(profile.get("model_name") or ""), str(profile.get("scope") or ""),
                str(profile.get("precision") or ""), tuple(shape),
            )
            if not all(key[:3]) or key in self._factors:
                raise ValueError("candidate peak calibration profile is missing or duplicated")
            self._factors[key] = factor
        if covered_count > cohort_count:
            raise ValueError("candidate peak calibration profile counts exceed cohort")

    def estimate(
        self, prediction: dict[str, float], specs: list[BackboneSpec],
    ) -> ResourceRequirements:
        resources = prediction_resource_requirements(prediction)
        if self._pilot_profiles:
            if not specs:
                return resources
            factors = []
            for spec in specs:
                if (len(spec.input_shapes) != 1
                        or len(spec.input_shapes[0]) != 4
                        or any(type(value) is not int or value <= 0
                               for value in spec.input_shapes[0])
                        or spec.input_shapes[0][1] != 3):
                    return resources
                shape = spec.input_shapes[0]
                matching = [factor for names, scope_name, precisions, max_batch, max_side, factor
                            in self._pilot_profiles
                            if spec.model_name in names and spec.scope == scope_name
                            and spec.precision in precisions and shape[0] <= max_batch
                            and max(shape[2:]) <= max_side]
                if len(matching) != 1:
                    return resources
                factors.append(matching[0])
            backbone_mb = max(
                float(prediction[name]) for name in ("train_mem", "infer_mem")
                if name in prediction
            )
            resources.estimated_vram_mb = math.ceil(backbone_mb * max(factors))
            return resources
        if self._pilot_factor is not None:
            if (not specs or any(
                spec.model_name not in self._pilot_names
                or spec.scope != self._pilot_scope
                or spec.precision != self._pilot_precision
                or len(spec.input_shapes) != 1
                or len(spec.input_shapes[0]) != 4
                or any(type(value) is not int or value <= 0 for value in spec.input_shapes[0])
                or spec.input_shapes[0][0] > self._pilot_max_batch
                or spec.input_shapes[0][1] != 3
                or max(spec.input_shapes[0][2:]) > self._pilot_max_side
                for spec in specs
            )):
                return resources
            backbone_mb = max(
                float(prediction[name]) for name in ("train_mem", "infer_mem")
                if name in prediction
            )
            resources.estimated_vram_mb = math.ceil(backbone_mb * self._pilot_factor)
            return resources
        if len(specs) != 1 or len(specs[0].input_shapes) != 1:
            return resources
        spec = specs[0]
        key = (
            spec.model_name, spec.scope, spec.precision,
            tuple(spec.input_shapes[0]),
        )
        factor = self._factors.get(key)
        if factor is not None:
            backbone_mb = max(
                float(prediction[name]) for name in ("train_mem", "infer_mem")
                if name in prediction
            )
            resources.estimated_vram_mb = math.ceil(backbone_mb * factor)
        return resources
