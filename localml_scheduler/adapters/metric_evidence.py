"""Explicit final Petfinder metrics from complete candidate execution output."""

from __future__ import annotations

import math
import re


_FINAL_RMSE = re.compile(
    r"^[ \t]*(?:={2,}[ \t]*)?(?P<label>FINAL\s+ensemble\s+OOF|FINAL\s+validation|Overall\s+OOF|Validation)"
    r"\s+RMSE(?:\s*\([^\n)]*\))?\s*:\s*"
    r"(?P<value>[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)[ \t]*(?:={2,}[ \t]*)?$",
    re.IGNORECASE | re.MULTILINE,
)


def extract_explicit_final_rmse(
    term_out: list[str], *, task_description: object | None = None
) -> tuple[float, str] | None:
    """Return the last final RMSE, when the task is Petfinder if supplied."""
    if task_description is not None:
        description = str(task_description).casefold()
        if "petfinder" not in description and "pawpularity" not in description:
            return None
    matches = list(_FINAL_RMSE.finditer("".join(term_out)))
    if not matches:
        return None
    match = matches[-1]
    value = float(match.group("value"))
    if not math.isfinite(value) or value < 0:
        return None
    source = "_".join(match.group("label").lower().split()) + "_rmse"
    return value, source
