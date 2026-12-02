"""Conservative source prerequisite for exact generated-script update budgets.

This proves only the declared loop structure. Runtime loader length and actual
successful optimizer steps still require independent worker receipts.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from hashlib import sha256


@dataclass(frozen=True, slots=True)
class FixedTrainingPlan:
    source_sha256: str
    epochs: int
    loader_name: str
    optimizer_name: str
    loop_line: int
    steps_line: int
    step_line: int


def _assignment(statement: ast.stmt, name: str) -> ast.expr | None:
    if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
        if isinstance(statement.targets[0], ast.Name) and statement.targets[0].id == name:
            return statement.value
    return None


def _one_assignment(body: list[ast.stmt], name: str) -> tuple[int, ast.expr] | None:
    matches = [(index, value) for index, statement in enumerate(body)
               if (value := _assignment(statement, name)) is not None]
    return matches[0] if len(matches) == 1 else None


def _call_name(node: ast.AST, name: str) -> bool:
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == name


def _main_guard(node: ast.AST) -> bool:
    if not isinstance(node, ast.If) or node.orelse:
        return False
    test = node.test
    return (isinstance(test, ast.Compare) and len(test.ops) == len(test.comparators) == 1
            and isinstance(test.ops[0], ast.Eq)
            and ((isinstance(test.left, ast.Name) and test.left.id == "__name__"
                  and isinstance(test.comparators[0], ast.Constant)
                  and test.comparators[0].value == "__main__")
                 or (isinstance(test.left, ast.Constant) and test.left.value == "__main__"
                     and isinstance(test.comparators[0], ast.Name)
                     and test.comparators[0].id == "__name__")))


def _direct_lr_scheduler(body: list[ast.stmt], name: str, optimizer: str,
                         before_line: int) -> bool:
    """Recognize one direct PyTorch scheduler construction before training."""
    assignments = [node for node in body if _assignment(node, name) is not None]
    if len(assignments) != 1 or assignments[0].lineno >= before_line:
        return False
    value = _assignment(assignments[0], name)
    if not isinstance(value, ast.Call) or not value.args:
        return False
    if not isinstance(value.args[0], ast.Name) or value.args[0].id != optimizer:
        return False
    func = value.func
    if not isinstance(func, ast.Attribute) or func.attr not in {
            "CosineAnnealingLR", "SequentialLR"}:
        return False
    owner = func.value
    return (isinstance(owner, ast.Attribute) and owner.attr == "lr_scheduler"
            and isinstance(owner.value, ast.Attribute) and owner.value.attr == "optim"
            and isinstance(owner.value.value, ast.Name)
            and owner.value.value.id == "torch")


def extract_fixed_training_plan(source: str) -> FixedTrainingPlan | None:
    """Accept one literal-epoch, one-loader, one-step plan; abstain otherwise.

    Do not treat this result as an execution or predictor profile. In particular,
    the worker must later attest real ``len(train_loader)`` and each successful
    update before a v5.1.1 controller may use the resulting budget.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    scopes = [tree, *(node for node in tree.body
                      if isinstance(node, ast.FunctionDef) or _main_guard(node))]
    accepted: list[FixedTrainingPlan] = []
    for scope in scopes:
        body = scope.body
        epochs_assignment = _one_assignment(body, "TRAIN_EPOCHS")
        global_epochs = False
        if epochs_assignment is None and scope is not tree:
            # Generated scripts often keep an immutable literal configuration
            # above main().  Accept it only when it precedes that scope and is
            # the sole store to TRAIN_EPOCHS anywhere in the module.
            module_epochs = _one_assignment(tree.body, "TRAIN_EPOCHS")
            if (module_epochs is not None
                    and tree.body[module_epochs[0]].lineno < scope.lineno
                    and sum(isinstance(node, ast.Name)
                            and node.id == "TRAIN_EPOCHS"
                            and isinstance(node.ctx, (ast.Store, ast.Del))
                            for node in ast.walk(tree)) == 1):
                epochs_assignment = (-1, module_epochs[1])
                global_epochs = True
        steps_assignment = _one_assignment(body, "STEPS_PER_EPOCH")
        total_assignment = _one_assignment(body, "TOTAL_OPTIMIZER_UPDATES")
        if not all((epochs_assignment, steps_assignment, total_assignment)):
            continue
        epoch_index, epoch_value = epochs_assignment
        steps_index, steps_value = steps_assignment
        total_index, total_value = total_assignment
        if not (isinstance(epoch_value, ast.Constant)
                and type(epoch_value.value) is int and 1 <= epoch_value.value <= 100
                and _call_name(steps_value, "len") and len(steps_value.args) == 1
                and not steps_value.keywords
                and isinstance(steps_value.args[0], ast.Name)
                and isinstance(total_value, ast.BinOp) and isinstance(total_value.op, ast.Mult)
                and isinstance(total_value.left, ast.Name)
                and total_value.left.id == "TRAIN_EPOCHS"
                and isinstance(total_value.right, ast.Name)
                and total_value.right.id == "STEPS_PER_EPOCH"
                and epoch_index < steps_index < total_index):
            continue
        loader = steps_value.args[0].id
        protected = {"TRAIN_EPOCHS", "STEPS_PER_EPOCH", "TOTAL_OPTIMIZER_UPDATES"}
        stores = [node for node in ast.walk(scope) if isinstance(node, ast.Name)
                  and isinstance(node.ctx, (ast.Store, ast.Del))]
        expected_stores = {name: (0 if global_epochs and name == "TRAIN_EPOCHS" else 1)
                           for name in protected}
        if (any(sum(node.id == name for node in stores) != count
                for name, count in expected_stores.items())
                or any(node.id == loader and node.lineno >= steps_value.lineno
                       for node in stores)):
            continue
        loops = [(index, node) for index, node in enumerate(body)
                 if isinstance(node, ast.For) and _call_name(node.iter, "range")
                 and len(node.iter.args) == 1 and not node.iter.keywords
                 and isinstance(node.iter.args[0], ast.Name)
                 and node.iter.args[0].id == "TRAIN_EPOCHS"]
        if len(loops) != 1 or total_index >= loops[0][0]:
            continue
        outer = loops[0][1]
        inner = [node for node in outer.body
                 if isinstance(node, ast.For) and isinstance(node.iter, ast.Name)
                 and node.iter.id == loader]
        if len(inner) != 1 or outer.orelse or inner[0].orelse:
            continue
        # Every path through an epoch must enter the direct training loop and
        # perform its one update for each loader item. Validation/checkpoint
        # branches after that loop cannot skip an already completed update,
        # but an escape there could still skip later epochs.
        inner_index = outer.body.index(inner[0])
        before = outer.body[:inner_index]
        after = outer.body[inner_index + 1:]
        # A conditional learning-rate calculation may precede the direct step.
        # Its branches cannot skip that step: exits and additional loops are
        # rejected below, and the sole step must be a direct inner-loop stmt.
        risky_before_or_inside = (ast.Break, ast.Continue, ast.Return, ast.Raise,
                                  ast.Try, ast.AsyncFor, ast.While, ast.Match)
        risky_after = (ast.Break, ast.Continue, ast.Return, ast.Raise,
                       ast.Try, ast.AsyncFor, ast.While)
        if (any(isinstance(node, risky_before_or_inside)
                for statement in [*before, inner[0]] for node in ast.walk(statement))
                or any(isinstance(node, risky_after)
                       for statement in after for node in ast.walk(statement))):
            continue
        if any(isinstance(node, ast.For)
               for statement in before for node in ast.walk(statement)):
            continue
        if any(isinstance(node, ast.For) and node is not inner[0]
               for node in ast.walk(inner[0])):
            continue
        updates = [statement.value for statement in inner[0].body
                   if isinstance(statement, ast.Expr)
                   and isinstance(statement.value, ast.Call)
                   and isinstance(statement.value.func, ast.Attribute)
                   and statement.value.func.attr == "step"
                   and isinstance(statement.value.func.value, ast.Name)
                   and not statement.value.args and not statement.value.keywords]
        if len(updates) not in (1, 2):
            continue
        optimizer = updates[0].func.value.id
        if len(updates) == 2:
            scheduler = updates[1].func.value.id
            if (scheduler == optimizer or updates[1].lineno <= updates[0].lineno
                    or not _direct_lr_scheduler(body, scheduler, optimizer, outer.lineno)
                    or sum(node.id == scheduler for node in ast.walk(scope)
                           if isinstance(node, ast.Name)
                           and isinstance(node.ctx, (ast.Store, ast.Del))) != 1
                    or sum(isinstance(node, ast.Call)
                           and isinstance(node.func, ast.Attribute)
                           and node.func.attr == "step"
                           and isinstance(node.func.value, ast.Name)
                           and node.func.value.id == scheduler
                           for node in ast.walk(scope)) != 1):
                continue
        if any(isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del))
               and node.id in {"TRAIN_EPOCHS", "STEPS_PER_EPOCH", "TOTAL_OPTIMIZER_UPDATES", loader}
               for node in ast.walk(outer)):
            continue
        # The named optimizer must have only this one step call in the scope.
        step_calls = [node for node in ast.walk(scope) if isinstance(node, ast.Call)
                      and isinstance(node.func, ast.Attribute) and node.func.attr == "step"
                      and isinstance(node.func.value, ast.Name)
                      and node.func.value.id == optimizer]
        if len(step_calls) != 1 or step_calls[0] is not updates[0]:
            continue
        accepted.append(FixedTrainingPlan(
            sha256(source.encode()).hexdigest(), epoch_value.value, loader,
            optimizer, outer.lineno, steps_value.lineno, updates[0].lineno,
        ))
    return accepted[0] if len(accepted) == 1 else None
