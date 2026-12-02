"""Cheap, shared source gate for the two paired generated-code arms.

This checks declarations before execution. The scheduler's isolated workers
remain responsible for validating their truth and measuring real updates.
"""

from __future__ import annotations

import ast


REQUIRED_ADAPTER_METHODS = frozenset({
    "build_model", "build_optimizer", "build_train_batch",
    "build_validation_batch", "training_step", "validation_step",
    "build_training_loader",
})


def missing_paired_evidence(code: str) -> tuple[str, ...]:
    """Return absent source prerequisites without importing candidate code."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return ("valid Python source",)
    missing: list[str] = []
    adapters = [item for item in tree.body
                if isinstance(item, ast.ClassDef) and item.name == "CandidateAdapter"]
    if len(adapters) != 1:
        missing.append("one top-level CandidateAdapter")
    else:
        methods = {item.name for item in adapters[0].body
                   if isinstance(item, ast.FunctionDef)}
        missing.extend(sorted(REQUIRED_ADAPTER_METHODS - methods))
    assignments: dict[str, list[ast.expr]] = {}
    for item in tree.body:
        if isinstance(item, ast.Assign) and len(item.targets) == 1 \
                and isinstance(item.targets[0], ast.Name):
            assignments.setdefault(item.targets[0].id, []).append(item.value)
    batch = assignments.get("BATCH_TRAIN", [])
    if len(batch) != 1 or not isinstance(batch[0], ast.Constant) \
            or type(batch[0].value) is not int or batch[0].value <= 0:
        missing.append("literal positive BATCH_TRAIN")
    contracts = assignments.get("V511_WORKLOAD_CONTRACT", [])
    try:
        contract = ast.literal_eval(contracts[0]) if len(contracts) == 1 else None
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        contract = None
    if not isinstance(contract, dict) or contract.get("entry") != "CandidateAdapter" \
            or contract.get("mode") != "candidate_adapter" \
            or contract.get("version") != "mlevolve.perfseer_workload.v1":
        missing.append("literal V511_WORKLOAD_CONTRACT")
    for item in ast.walk(tree):
        if not isinstance(item, ast.Call):
            continue
        if any(keyword.arg == "pretrained"
               and not (isinstance(keyword.value, ast.Constant)
                        and keyword.value.value is False)
               for keyword in item.keywords):
            missing.append("offline model construction without pretrained download")
            break
        if any(keyword.arg == "weights"
               and not (isinstance(keyword.value, ast.Constant)
                        and keyword.value.value is None)
               for keyword in item.keywords):
            missing.append("offline model construction without pretrained download")
            break
    # The exact loop and loader proof is more involved and belongs to the
    # source-bound scheduler worker. This gate prevents the observed systemic
    # omission in both arms without claiming a valid runtime profile.
    epochs = [item.value for item in ast.walk(tree)
              if isinstance(item, ast.Assign)
              and len(item.targets) == 1
              and isinstance(item.targets[0], ast.Name)
              and item.targets[0].id == "TRAIN_EPOCHS"]
    if len(epochs) != 1 or not isinstance(epochs[0], ast.Constant) \
            or type(epochs[0].value) is not int \
            or not 1 <= epochs[0].value <= 100:
        missing.append("one literal positive TRAIN_EPOCHS")
    for name in ("STEPS_PER_EPOCH", "TOTAL_OPTIMIZER_UPDATES"):
        if not any(isinstance(item, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == name
                           for target in item.targets)
                   for item in ast.walk(tree)):
            missing.append(name)
    return tuple(missing)
