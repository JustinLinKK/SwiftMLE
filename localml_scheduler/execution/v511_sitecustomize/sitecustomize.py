"""Opt-in generated-script measurement; imported before the candidate runs."""

from __future__ import annotations

import os
from pathlib import Path
import sys


_source = os.environ.get("LIGHTNING_V511_EVIDENCE_SOURCE")
_receipt = os.environ.get("LIGHTNING_V511_EVIDENCE_RECEIPT")
_digest = os.environ.get("LIGHTNING_V511_EVIDENCE_SHA256")
if len({_source is not None, _receipt is not None, _digest is not None}) != 1:
    raise RuntimeError("incomplete v5.1.1 training evidence environment")
if _source and _receipt and _digest and Path(sys.argv[0]).resolve() == Path(_source).resolve():
    from localml_scheduler.adapters.v511_training_receipts import TrainingReceiptRecorder

    _training_recorder = TrainingReceiptRecorder(Path(_source), Path(_receipt)).install()
    if _training_recorder.plan.source_sha256 != _digest:
        _training_recorder.close()
        raise RuntimeError("generated candidate source changed after host admission")
