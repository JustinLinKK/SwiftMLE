"""ML-Master adapter for candidate-specific pretrained PerfSeer estimates."""

from __future__ import annotations

from .paths import expose_components

expose_components()

from localml_scheduler.adapters.perfseer_candidate import CandidatePredictor, PredictionUnavailable  # noqa: E402


class PredictorPlugin(CandidatePredictor):
    """Compatibility name used by the ML-Master plugin manager."""
