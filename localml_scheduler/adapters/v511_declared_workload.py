"""Read an optional source-bound v5.1.1 workload declaration without import."""

from __future__ import annotations

import ast
from pathlib import Path

from ..prediction.source_contract import ContractError, WorkloadContract
from .v511_fixed_training_plan import extract_fixed_training_plan


def _literal_assignment(tree: ast.Module, name: str):
    matches = [statement.value for statement in tree.body
               if isinstance(statement, ast.Assign)
               and len(statement.targets) == 1
               and isinstance(statement.targets[0], ast.Name)
               and statement.targets[0].id == name]
    if len(matches) != 1:
        return None
    try:
        return ast.literal_eval(matches[0])
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return None


def declared_workload_metadata(source_path: Path) -> dict | None:
    """Accept only an explicit literal, fixed-budget CandidateAdapter recipe.

    The CPU graph worker still has to validate the adapter against this recipe.
    This function does not emit a profile or measured memory reservation.
    """
    source_path = Path(source_path).resolve(strict=True)
    source = source_path.read_text(encoding="utf-8")
    plan = extract_fixed_training_plan(source)
    if plan is None:
        return None
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    if sum(isinstance(item, ast.ClassDef) and item.name == "CandidateAdapter"
           for item in tree.body) != 1:
        return None
    batch = _literal_assignment(tree, "BATCH_TRAIN")
    raw = _literal_assignment(tree, "V511_WORKLOAD_CONTRACT")
    if type(batch) is not int or batch <= 0 or not isinstance(raw, dict):
        return None
    try:
        contract = WorkloadContract.parse(
            raw,
            request={"batch_size": batch, "precision": "fp32_ieee"},
            metadata={},
        )
    except (ContractError, ValueError, KeyError, TypeError):
        return None
    if contract.mode != "candidate_adapter" or contract.entry != "CandidateAdapter":
        return None
    return {
        "v511_declared_source_sha256": plan.source_sha256,
        "resolved_batch_size": batch,
        "runtime_planned_epochs": plan.epochs,
        "perfseer_model": {
            "source_path": str(source_path),
            "workload_contract": contract.raw,
            "precision": "fp32_ieee",
        },
    }
