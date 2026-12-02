"""Recognize an identical CPU-probeable training loader in a fixed plan."""

from __future__ import annotations

import ast
from dataclasses import dataclass

from .v511_fixed_training_plan import extract_fixed_training_plan


@dataclass(frozen=True, slots=True)
class LoaderContract:
    source_sha256: str
    loader_name: str
    loader_line: int
    steps_line: int
    adapter_method_line: int


def _main_guard(node: ast.stmt) -> bool:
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


def extract_loader_contract(source: str) -> LoaderContract | None:
    """Accept only a direct, single adapter loader used by the proven loop.

    This proves source structure, not dataset length or runtime determinism.
    A separate isolated CPU worker must call the method and check the result.
    """
    plan = extract_fixed_training_plan(source)
    if plan is None:
        return None
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    adapters = [node for node in tree.body if isinstance(node, ast.ClassDef)
                and node.name == "CandidateAdapter"]
    if len(adapters) != 1:
        return None
    methods = [node for node in adapters[0].body if isinstance(node, ast.FunctionDef)
               and node.name == "build_training_loader"]
    if (len(methods) != 1 or methods[0].decorator_list
            or len(methods[0].args.posonlyargs) != 0
            or [arg.arg for arg in methods[0].args.args] != ["self"]
            or methods[0].args.vararg is not None or methods[0].args.kwarg is not None
            or methods[0].args.kwonlyargs):
        return None
    if any(isinstance(node, (ast.AsyncFunctionDef, ast.ClassDef))
           and node.name in {"CandidateAdapter", "build_training_loader"}
           for node in tree.body if node is not adapters[0]):
        return None
    scopes = [tree, *(node for node in tree.body
                      if isinstance(node, ast.FunctionDef) or _main_guard(node))]
    candidates = []
    for scope in scopes:
        if not any(isinstance(node, ast.For) and node.lineno == plan.loop_line
                   for node in scope.body):
            continue
        loads = [node for node in scope.body if isinstance(node, ast.Assign)
                 and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                 and node.targets[0].id == plan.loader_name]
        if len(loads) != 1 or loads[0].lineno >= plan.steps_line:
            continue
        call = loads[0].value
        if (not isinstance(call, ast.Call) or call.args or call.keywords
                or not isinstance(call.func, ast.Attribute)
                or call.func.attr != "build_training_loader"):
            continue
        owner = call.func.value
        if isinstance(owner, ast.Name):
            # An immediately preceding, single assignment is equivalent to
            # CandidateAdapter().build_training_loader().  Do not accept an
            # alias that can be rebound before the measured loader is built.
            load_index = scope.body.index(loads[0])
            if load_index == 0:
                continue
            alias = scope.body[load_index - 1]
            if (not isinstance(alias, ast.Assign) or len(alias.targets) != 1
                    or not isinstance(alias.targets[0], ast.Name)
                    or alias.targets[0].id != owner.id
                    or sum(isinstance(node, ast.Name) and node.id == owner.id
                           and isinstance(node.ctx, (ast.Store, ast.Del))
                           for node in ast.walk(scope)) != 1):
                continue
            owner = alias.value
        if (not isinstance(owner, ast.Call) or owner.args or owner.keywords
                or not isinstance(owner.func, ast.Name)
                or owner.func.id != "CandidateAdapter"):
            continue
        if sum(isinstance(node, ast.Name) and node.id == plan.loader_name
               and isinstance(node.ctx, (ast.Store, ast.Del))
               for node in ast.walk(scope)) != 1:
            continue
        candidates.append(loads[0])
    if len(candidates) != 1:
        return None
    return LoaderContract(plan.source_sha256, plan.loader_name,
                          candidates[0].lineno, plan.steps_line, methods[0].lineno)
