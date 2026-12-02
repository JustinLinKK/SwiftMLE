"""Side-effect-free, bounded model extraction for PerfSeer candidate estimates.

Only explicit ``timm`` and TorchVision model factories are reconstructed. The
generated training script is parsed, never imported.  Unsupported candidates
return no specs instead of receiving a guessed model estimate.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
from dataclasses import dataclass

from ..domain import ResourceRequirements


@dataclass(frozen=True)
class BackboneSpec:
    model_name: str
    input_shapes: list[list[int]]
    precision: str
    source: str
    scope: str = "timm_backbone_only"


class PredictionUnavailable(RuntimeError):
    """A required candidate prediction could not be produced safely."""


class PredictionUnsupportedCandidate(PredictionUnavailable):
    """The candidate has no safely reconstructable backbone for prediction."""


def extract_timm_backbones(code: str) -> list[BackboneSpec]:
    tree = ast.parse(code)
    constants: dict[str, object] = {}
    class_constants: dict[str, object] = {}
    torch_names: set[str] = set()
    for statement in tree.body:
        if not isinstance(statement, ast.ClassDef):
            continue
        for member in statement.body:
            if not isinstance(member, ast.Assign):
                continue
            try:
                value = ast.literal_eval(member.value)
            except (ValueError, TypeError, SyntaxError, MemoryError):
                continue
            for target in member.targets:
                if isinstance(target, ast.Name):
                    class_constants[f"{statement.name}.{target.id}"] = value

    builtin_int_available = not any(
        (
            isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            and statement.name == "int"
        ) or (
            isinstance(statement, (ast.Assign, ast.AnnAssign))
            and any(
                isinstance(target, ast.Name) and target.id == "int"
                for target in (statement.targets if isinstance(statement, ast.Assign) else [statement.target])
            )
        )
        for statement in tree.body
    )

    def static_value(node: ast.AST) -> object | None:
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            mapping_name = node.value.id
            mapping = constants.get(mapping_name)
            key = static_value(node.slice)
            if not isinstance(mapping, dict) or not isinstance(key, str):
                return None
            stores = [
                item for item in ast.walk(tree)
                if isinstance(item, ast.Name)
                and item.id == mapping_name
                and isinstance(item.ctx, (ast.Store, ast.Del))
            ]
            if len(stores) != 1 or any(
                (
                    isinstance(item, ast.Subscript)
                    and isinstance(item.value, ast.Name)
                    and item.value.id == mapping_name
                    and isinstance(item.ctx, (ast.Store, ast.Del))
                ) or (
                    isinstance(item, ast.Call)
                    and (
                        isinstance(item.func, ast.Attribute)
                        and isinstance(item.func.value, ast.Name)
                        and item.func.value.id == mapping_name
                        or any(isinstance(arg, ast.Name) and arg.id == mapping_name for arg in item.args)
                    )
                ) or (
                    isinstance(item, ast.Assign)
                    and isinstance(item.value, ast.Name)
                    and item.value.id == mapping_name
                )
                for item in ast.walk(tree)
            ):
                return None
            return mapping.get(key)
        if isinstance(node, ast.Dict) and len(node.keys) <= 128:
            mapping: dict[str, object | None] = {}
            for key, value in zip(node.keys, node.values):
                name = static_value(key) if key is not None else None
                if not isinstance(name, str):
                    return None
                mapping[name] = static_value(value)
            return mapping
        if isinstance(node, ast.Call) and not node.keywords:
            if (
                builtin_int_available
                and isinstance(node.func, ast.Name)
                and node.func.id == "int"
                and len(node.args) == 1
            ):
                value = static_value(node.args[0])
                return value if type(value) is int else None
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "get"
                and isinstance(node.func.value, ast.Name)
                and 1 <= len(node.args) <= 2
            ):
                mapping = constants.get(node.func.value.id)
                name = static_value(node.args[0])
                if isinstance(mapping, dict) and isinstance(name, str):
                    if name in mapping:
                        return mapping[name]
                    return static_value(node.args[1]) if len(node.args) == 2 else None
        if (
            isinstance(node, ast.Call)
            and not node.args and not node.keywords
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "is_available"
            and isinstance(node.func.value, ast.Attribute)
            and node.func.value.attr == "cuda"
            and isinstance(node.func.value.value, ast.Name)
            and node.func.value.value.id in torch_names
        ):
            # The candidate is a GPU training job; resolve only this exact,
            # imported CUDA-availability expression without executing code.
            return True
        if isinstance(node, ast.IfExp):
            condition = static_value(node.test)
            if type(condition) is bool:
                return static_value(node.body if condition else node.orelse)
            return None
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            value = static_value(node.operand)
            return not value if type(value) is bool else None
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            return class_constants.get(f"{node.value.id}.{node.attr}")
        if isinstance(node, ast.Name):
            return constants.get(node.id)
        if isinstance(node, (ast.Tuple, ast.List)):
            values = [static_value(item) for item in node.elts]
            if all(value is not None for value in values):
                return tuple(values) if isinstance(node, ast.Tuple) else values
            return None
        try:
            return ast.literal_eval(node)
        except (ValueError, TypeError, SyntaxError, MemoryError):
            return None

    for statement in tree.body:
        if isinstance(statement, ast.Import):
            torch_names.update(
                alias.asname or "torch"
                for alias in statement.names if alias.name == "torch"
            )
        if isinstance(statement, (ast.Assign, ast.AnnAssign)):
            targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
            value = static_value(statement.value)
            for target in targets:
                if isinstance(target, ast.Name):
                    torch_names.discard(target.id)
                    if value is None:
                        constants.pop(target.id, None)
                    else:
                        constants[target.id] = value
                elif isinstance(target, (ast.Tuple, ast.List)) and isinstance(value, (tuple, list)):
                    if len(target.elts) == len(value):
                        for item, item_value in zip(target.elts, value):
                            if isinstance(item, ast.Name):
                                constants[item.id] = item_value
                elif isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
                    constants.pop(target.value.id, None)
        if (
            isinstance(statement, ast.Expr)
            and isinstance(statement.value, ast.Call)
            and isinstance(statement.value.func, ast.Attribute)
            and isinstance(statement.value.func.value, ast.Name)
            and statement.value.func.attr in {"update", "setdefault", "pop", "clear", "__setitem__"}
        ):
            constants.pop(statement.value.func.value.id, None)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            defaulted = node.args.args[-len(node.args.defaults):] if node.args.defaults else []
            for argument, default in zip(defaulted, node.args.defaults):
                if argument.arg not in constants:
                    value = static_value(default)
                    if value is not None:
                        constants[argument.arg] = value

    parents = {
        child: parent
        for parent in ast.walk(tree)
        for child in ast.iter_child_nodes(parent)
    }

    def gpu_branch_literal(name: str, scope: ast.AST, before_line: int) -> object | None:
        """Resolve one unchanged CUDA-availability branch, without running code."""
        main_guard = (
            isinstance(scope, ast.If)
            and scope in tree.body
            and isinstance(scope.test, ast.Compare)
            and isinstance(scope.test.left, ast.Name)
            and scope.test.left.id == "__name__"
            and len(scope.test.ops) == len(scope.test.comparators) == 1
            and isinstance(scope.test.ops[0], ast.Eq)
            and isinstance(scope.test.comparators[0], ast.Constant)
            and scope.test.comparators[0].value == "__main__"
        )
        if not isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)) and not main_guard:
            return None
        if (
            isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef))
            and any(arg.arg in torch_names for arg in scope.args.args)
        ) or any(
            isinstance(node, ast.Name)
            and isinstance(node.ctx, (ast.Store, ast.Del))
            and node.id in torch_names
            for node in ast.walk(scope)
        ) or any(
            (
                isinstance(node, ast.Import)
                and any((alias.asname or alias.name.split(".")[0]) in torch_names for alias in node.names)
            ) or (
                isinstance(node, ast.ImportFrom)
                and any((alias.asname or alias.name) in torch_names for alias in node.names)
            )
            for node in ast.walk(scope)
        ):
            return None
        branches = [
            node for node in scope.body
            if isinstance(node, ast.If)
            and isinstance(node.test, ast.Name)
            and node.lineno < before_line
        ]
        for branch in branches:
            flag = branch.test.id
            flags = [
                node for node in scope.body
                if isinstance(node, ast.Assign)
                and node.lineno < branch.lineno
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == flag
            ]
            if len(flags) != 1:
                continue
            test = flags[0].value
            if not (
                isinstance(test, ast.Compare)
                and len(test.ops) == len(test.comparators) == 1
                and isinstance(test.ops[0], ast.Eq)
                and isinstance(test.left, ast.Attribute)
                and test.left.attr == "type"
                and isinstance(test.left.value, ast.Name)
                and isinstance(test.comparators[0], ast.Constant)
                and test.comparators[0].value == "cuda"
            ):
                continue
            device_name = test.left.value.id
            devices = [
                node for node in scope.body
                if isinstance(node, ast.Assign)
                and node.lineno < flags[0].lineno
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == device_name
            ]
            if len(devices) != 1:
                continue
            device_call = devices[0].value
            if not (
                isinstance(device_call, ast.Call)
                and isinstance(device_call.func, ast.Attribute)
                and device_call.func.attr == "device"
                and isinstance(device_call.func.value, ast.Name)
                and device_call.func.value.id in torch_names
                and len(device_call.args) == 1
                and not device_call.keywords
                and isinstance(device_call.args[0], ast.IfExp)
            ):
                continue
            selected_device = static_value(device_call.args[0])
            if selected_device not in {"cuda", "cpu"}:
                continue
            def assigned_value(body: list[ast.stmt]) -> object | None:
                found: list[object] = []
                for assignment in body:
                    if not isinstance(assignment, ast.Assign):
                        continue
                    resolved = static_value(assignment.value)
                    for target in assignment.targets:
                        if isinstance(target, ast.Name) and target.id == name:
                            found.append(resolved)
                        elif isinstance(target, (ast.Tuple, ast.List)) and isinstance(resolved, (tuple, list)):
                            if len(target.elts) == len(resolved):
                                found.extend(
                                    value for member, value in zip(target.elts, resolved)
                                    if isinstance(member, ast.Name) and member.id == name
                                )
                return found[0] if len(found) == 1 else None
            true_value = assigned_value(branch.body)
            false_value = assigned_value(branch.orelse)
            if true_value is None or false_value is None:
                continue
            tracked = {name, flag, device_name}
            stores = {
                key: sum(
                    isinstance(node, ast.Name)
                    and isinstance(node.ctx, (ast.Store, ast.Del))
                    and node.id == key
                    and node.lineno < before_line
                    for node in ast.walk(scope)
                )
                for key in tracked
            }
            if stores[name] != 2 or stores[flag] != 1 or stores[device_name] != 1:
                continue
            return true_value if selected_device == "cuda" else false_value
        return None

    def positive_int(*names: str) -> int | None:
        for name in names:
            value = constants.get(name)
            if type(value) is int and 0 < value <= 4096:
                return value
        return None

    def batch_scope(call: ast.Call) -> ast.AST | None:
        scope = parents.get(call)
        while scope is not None and not (
            isinstance(scope, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef))
            or (
                isinstance(scope, ast.If)
                and scope in tree.body
                and isinstance(scope.test, ast.Compare)
                and isinstance(scope.test.left, ast.Name)
                and scope.test.left.id == "__name__"
                and len(scope.test.ops) == len(scope.test.comparators) == 1
                and isinstance(scope.test.ops[0], ast.Eq)
                and isinstance(scope.test.comparators[0], ast.Constant)
                and scope.test.comparators[0].value == "__main__"
            )
        ):
            scope = parents.get(scope)
        return scope

    def local_batch_int(name: str, scope: ast.AST, before_line: int) -> int | None:
        assignments = [
            statement.value
            for statement in scope.body
            if isinstance(statement, ast.Assign)
            and statement.lineno < before_line
            and any(
                isinstance(target, ast.Name) and target.id == name
                for target in statement.targets
            )
        ]
        if not assignments:
            branch_value = gpu_branch_literal(name, scope, before_line)
            if type(branch_value) is int and 0 < branch_value <= 4096:
                return branch_value
            # Generated Petfinder scripts often bind ``res, bs, workers`` in
            # an explicit CUDA/CPU branch in their __main__ guard. Resolve
            # only the branch selected by an unshadowed torch CUDA probe;
            # never guess from the CPU branch or a later reassignment.
            branches = [
                statement for statement in scope.body
                if isinstance(statement, ast.If)
                and statement.lineno < before_line
                and isinstance(statement.test, ast.Compare)
                and len(statement.test.ops) == len(statement.test.comparators) == 1
                and isinstance(statement.test.ops[0], ast.Eq)
                and (
                    isinstance(statement.test.left, ast.Name)
                    or isinstance(statement.test.left, ast.Attribute)
                    and statement.test.left.attr == "type"
                    and isinstance(statement.test.left.value, ast.Name)
                )
                and isinstance(statement.test.comparators[0], ast.Constant)
                and statement.test.comparators[0].value in {"cuda", "cpu"}
            ]
            shadowed_torch = any(
                isinstance(item, ast.Name)
                and isinstance(item.ctx, (ast.Store, ast.Del))
                and item.id in torch_names and item.lineno < before_line
                for item in ast.walk(scope)
            )
            if len(branches) != 1 or shadowed_torch or (
                isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef))
                and any(arg.arg in torch_names for arg in scope.args.args)
            ):
                return None
            branch = branches[0]
            left = branch.test.left
            device_name = left.id if isinstance(left, ast.Name) else left.value.id
            device_bindings = [
                statement for statement in scope.body
                if isinstance(statement, ast.Assign)
                and statement.lineno < branch.lineno
                and len(statement.targets) == 1
                and isinstance(statement.targets[0], ast.Name)
                and statement.targets[0].id == device_name
            ]
            device_stores = [
                item for item in ast.walk(scope)
                if isinstance(item, ast.Name)
                and isinstance(item.ctx, (ast.Store, ast.Del))
                and item.id == device_name and item.lineno < before_line
            ]
            if len(device_bindings) != 1 or len(device_stores) != 1:
                return None
            device_value = static_value(device_bindings[0].value)
            if isinstance(left, ast.Attribute):
                device_call = device_bindings[0].value
                if not (
                    isinstance(device_call, ast.Call)
                    and isinstance(device_call.func, ast.Attribute)
                    and device_call.func.attr == "device"
                    and isinstance(device_call.func.value, ast.Name)
                    and device_call.func.value.id in torch_names
                    and len(device_call.args) == 1
                    and not device_call.keywords
                ):
                    return None
                device_value = static_value(device_call.args[0])
            if device_value not in {"cuda", "cpu"}:
                return None
            branch_assignments = []
            for body in (branch.body, branch.orelse):
                for statement in body:
                    if not isinstance(statement, ast.Assign) or len(statement.targets) != 1:
                        continue
                    target = statement.targets[0]
                    if isinstance(target, ast.Name) and target.id == name:
                        branch_assignments.append((statement, body is branch.body, static_value(statement.value)))
                        continue
                    if not isinstance(target, (ast.Tuple, ast.List)):
                        continue
                    values = static_value(statement.value)
                    if not isinstance(values, (tuple, list)) or len(values) != len(target.elts):
                        continue
                    for item, item_value in zip(target.elts, values):
                        if isinstance(item, ast.Name) and item.id == name:
                            branch_assignments.append((statement, body is branch.body, item_value))
            name_stores = [
                item for item in ast.walk(scope)
                if isinstance(item, ast.Name)
                and isinstance(item.ctx, (ast.Store, ast.Del))
                and item.id == name and item.lineno < before_line
            ]
            if len(branch_assignments) != len(name_stores):
                return None
            selected_body = device_value == branch.test.comparators[0].value
            selected = [
                value for _, in_body, value in branch_assignments
                if in_body == selected_body
            ]
            if len(selected) != 1:
                return None
            value = selected[0]
            return value if type(value) is int and 0 < value <= 4096 else None
        if len(assignments) != 1:
            return None
        expression = assignments[0]
        value = static_value(expression)
        if (
            value is None
            and isinstance(expression, ast.IfExp)
            and isinstance(expression.test, ast.Name)
        ):
            signal = expression.test.id
            bindings = [
                statement.value
                for statement in scope.body
                if isinstance(statement, ast.Assign)
                and statement.lineno < expression.lineno
                and any(
                    isinstance(target, ast.Name) and target.id == signal
                    for target in statement.targets
                )
            ]
            signal_stores = [
                item for item in ast.walk(scope)
                if isinstance(item, ast.Name)
                and isinstance(item.ctx, ast.Store)
                and item.id == signal
                and item.lineno < expression.lineno
            ]
            shadowed_torch = any(
                isinstance(item, ast.Name)
                and isinstance(item.ctx, ast.Store)
                and item.id in torch_names
                and item.lineno < before_line
                for item in ast.walk(scope)
            ) or (
                isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef))
                and any(arg.arg in torch_names for arg in scope.args.args)
            )
            if len(bindings) == len(signal_stores) == 1 and not shadowed_torch:
                signal_value = static_value(bindings[0])
                if type(signal_value) is bool:
                    value = static_value(expression.body if signal_value else expression.orelse)
        if value is None and isinstance(expression, ast.IfExp):
            test = expression.test
            if (
                isinstance(test, ast.Compare)
                and len(test.ops) == len(test.comparators) == 1
                and isinstance(test.ops[0], ast.Eq)
                and isinstance(test.left, ast.Attribute)
                and test.left.attr == "type"
                and isinstance(test.left.value, ast.Name)
                and isinstance(test.comparators[0], ast.Constant)
                and test.comparators[0].value in {"cuda", "cpu"}
            ):
                device_name = test.left.value.id
                device_bindings = [
                    statement.value for statement in scope.body
                    if isinstance(statement, ast.Assign)
                    and statement.lineno < expression.lineno
                    and any(isinstance(target, ast.Name) and target.id == device_name
                            for target in statement.targets)
                ]
                device_stores = [
                    item for item in ast.walk(scope)
                    if isinstance(item, ast.Name) and isinstance(item.ctx, ast.Store)
                    and item.id == device_name and item.lineno < before_line
                ]
                if (
                    not device_bindings
                    and isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and scope in tree.body
                    and not any(arg.arg == device_name for arg in scope.args.args)
                    and not any(
                        isinstance(item, ast.Name)
                        and isinstance(item.ctx, (ast.Store, ast.Del))
                        and item.id == device_name
                        for item in ast.walk(scope)
                    )
                ):
                    device_bindings = [
                        statement.value for statement in tree.body
                        if isinstance(statement, ast.Assign)
                        and statement.lineno < scope.lineno
                        and len(statement.targets) == 1
                        and isinstance(statement.targets[0], ast.Name)
                        and statement.targets[0].id == device_name
                    ]
                    device_stores = [
                        item for item in ast.walk(tree)
                        if isinstance(item, ast.Name)
                        and isinstance(item.ctx, (ast.Store, ast.Del))
                        and item.id == device_name
                    ]
                shadowed_torch = any(
                    isinstance(item, ast.Name) and isinstance(item.ctx, ast.Store)
                    and item.id in torch_names and item.lineno < before_line
                    for item in ast.walk(scope)
                ) or (
                    isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and any(arg.arg in torch_names for arg in scope.args.args)
                )
                if len(device_bindings) == len(device_stores) == 1 and not shadowed_torch:
                    binding = device_bindings[0]
                    if (
                        isinstance(binding, ast.Call)
                        and isinstance(binding.func, ast.Attribute)
                        and isinstance(binding.func.value, ast.Name)
                        and binding.func.value.id in torch_names
                        and binding.func.attr == "device"
                        and len(binding.args) == 1 and not binding.keywords
                        and isinstance(binding.args[0], ast.IfExp)
                    ):
                        selected = static_value(binding.args[0])
                        if selected in {"cuda", "cpu"}:
                            branch = selected == test.comparators[0].value
                            value = static_value(expression.body if branch else expression.orelse)
        return value if type(value) is int and 0 < value <= 4096 else None

    def loader_kwargs_batch(name: str, scope: ast.AST, call: ast.Call) -> int | None:
        definitions = [
            statement for statement in scope.body
            if isinstance(statement, ast.Assign)
            and statement.lineno < call.lineno
            and any(isinstance(target, ast.Name) and target.id == name
                    for target in statement.targets)
        ]
        if len(definitions) != 1:
            return None
        definition = definitions[0]
        initializer = definition.value
        if not (
            isinstance(initializer, ast.Call)
            and isinstance(initializer.func, ast.Name)
            and initializer.func.id == "dict"
            and not initializer.args
            and all(keyword.arg is not None for keyword in initializer.keywords)
        ):
            return None
        if any(
            isinstance(statement, (ast.FunctionDef, ast.ClassDef)) and statement.name == "dict"
            or isinstance(statement, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "dict"
                    for target in statement.targets)
            for statement in tree.body
        ) or any(
            isinstance(item, ast.Name) and isinstance(item.ctx, ast.Store)
            and item.id == "dict" and item.lineno < call.lineno
            for item in ast.walk(scope)
        ):
            return None
        if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)) and any(
            arg.arg == "dict" for arg in scope.args.args
        ):
            return None
        for item in ast.walk(scope):
            if not definition.lineno < getattr(item, "lineno", -1) < call.lineno:
                continue
            if isinstance(item, ast.Name) and isinstance(item.ctx, (ast.Store, ast.Del)) and item.id == name:
                return None
            if isinstance(item, ast.Subscript) and isinstance(item.ctx, (ast.Store, ast.Del)) and (
                isinstance(item.value, ast.Name) and item.value.id == name
            ) and (not isinstance(item.slice, ast.Constant) or item.slice.value == "batch_size"):
                return None
            if isinstance(item, ast.Call) and isinstance(item.func, ast.Attribute) and (
                isinstance(item.func.value, ast.Name) and item.func.value.id == name
            ):
                return None
            if isinstance(item, ast.Assign) and isinstance(item.value, ast.Name) and item.value.id == name:
                return None
            if isinstance(item, ast.Call) and any(
                isinstance(arg, ast.Name) and arg.id == name for arg in item.args
            ):
                return None
        declared = [keyword.value for keyword in initializer.keywords if keyword.arg == "batch_size"]
        if len(declared) != 1:
            return None
        value = declared[0]
        if isinstance(value, ast.Name):
            return local_batch_int(value.id, scope, definition.lineno)
        resolved = static_value(value)
        return resolved if type(resolved) is int and 0 < resolved <= 4096 else None

    batch = positive_int("BATCH_SIZE", "batch_size", "TRAIN_BATCH_SIZE", "BS", "BATCH")

    def local_main_training_batch() -> int | None:
        """Accept only a single literal batch passed to a real training loop."""
        mains = [
            node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "main"
        ]
        trainers = [
            node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "train_epoch"
        ]
        if len(mains) != 1 or len(trainers) != 1:
            return None
        main, trainer = mains[0], trainers[0]
        if not any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "main"
            for statement in tree.body if isinstance(statement, ast.If)
            for node in ast.walk(statement)
        ):
            return None
        bindings = [
            statement for statement in main.body
            if isinstance(statement, ast.Assign)
            and len(statement.targets) == 1
            and isinstance(statement.targets[0], ast.Name)
            and statement.targets[0].id == "bs"
        ]
        stores = [
            node for node in ast.walk(main)
            if isinstance(node, ast.Name)
            and node.id == "bs"
            and isinstance(node.ctx, (ast.Store, ast.Del))
        ]
        if len(bindings) != 1 or len(stores) != 1:
            return None
        value = static_value(bindings[0].value)
        if type(value) is not int or not 0 < value <= 4096:
            return None
        parameters = [argument.arg for argument in trainer.args.args]
        if "bs" not in parameters:
            return None
        position = parameters.index("bs")
        if not any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "range"
            and len(node.args) >= 3
            and isinstance(node.args[2], ast.Name)
            and node.args[2].id == "bs"
            for node in ast.walk(trainer)
        ):
            return None
        calls = [
            node for node in ast.walk(main)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "train_epoch"
        ]
        if not calls or any(
            len(call.args) <= position
            or not isinstance(call.args[position], ast.Name)
            or call.args[position].id != "bs"
            or call.lineno <= bindings[0].lineno
            for call in calls
        ):
            return None
        return value

    if batch is None:
        batch = local_main_training_batch()
    side = positive_int("IMG_SIZE", "IMAGE_SIZE", "MODEL_INPUT_SIZE", "img_size", "image_size")
    crop_sides: list[int] = []
    resize_sides: list[int] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        called = node.func.attr if isinstance(node.func, ast.Attribute) else node.func.id if isinstance(node.func, ast.Name) else ""
        if batch is None and called == "DataLoader":
            for keyword in node.keywords:
                if keyword.arg == "batch_size":
                    if isinstance(keyword.value, ast.Constant) and type(keyword.value.value) is int:
                        batch = keyword.value.value
                    elif isinstance(keyword.value, ast.Name):
                        scope = batch_scope(node)
                        if scope is not None:
                            batch = local_batch_int(keyword.value.id, scope, node.lineno)
                            if batch is None and scope in tree.body and isinstance(
                                scope, (ast.FunctionDef, ast.AsyncFunctionDef)
                            ):
                                name = keyword.value.id
                                local_bindings = any(
                                    isinstance(item, ast.Name)
                                    and isinstance(item.ctx, (ast.Store, ast.Del))
                                    and item.id == name
                                    for item in ast.walk(scope)
                                ) or any(arg.arg == name for arg in scope.args.args)
                                global_bindings = sum(
                                    isinstance(item, ast.Name)
                                    and isinstance(item.ctx, (ast.Store, ast.Del))
                                    and item.id == name
                                    for item in ast.walk(tree)
                                )
                                other_bindings = any(
                                    isinstance(statement, (ast.FunctionDef, ast.ClassDef))
                                    and statement.name == name
                                    or isinstance(statement, ast.Import)
                                    and any((alias.asname or alias.name.split('.')[0]) == name
                                            for alias in statement.names)
                                    or isinstance(statement, ast.ImportFrom)
                                    and any((alias.asname or alias.name) == name
                                            for alias in statement.names)
                                    for statement in tree.body
                                )
                                if not local_bindings and global_bindings == 1 and not other_bindings:
                                    batch = local_batch_int(name, tree, len(code.splitlines()) + 1)
                elif keyword.arg is None and isinstance(keyword.value, ast.Name):
                    scope = batch_scope(node)
                    if scope is not None:
                        batch = loader_kwargs_batch(keyword.value.id, scope, node)
        if called in {"Resize", "CenterCrop", "RandomCrop", "RandomResizedCrop"} and node.args:
            value = static_value(node.args[0])
            inferred = None
            if type(value) is int and value > 0:
                inferred = value
            elif isinstance(value, (tuple, list)) and len(value) == 2 and value[0] == value[1] and type(value[0]) is int:
                inferred = value[0]
            if inferred is not None:
                (resize_sides if called == "Resize" else crop_sides).append(inferred)
    if side is None:
        side = max(crop_sides) if crop_sides else max(resize_sides) if resize_sides else None
    if batch is None or side is None:
        return []

    # A global adapter image size is not evidence of the size passed to a
    # backbone in the training path.  In particular, generated scripts may
    # bind a separate, branch-local resolution for feature extraction.
    def resize_scope(node: ast.AST) -> ast.AST | None:
        parent = parents.get(node)
        while parent is not None and not (
            isinstance(parent, (ast.FunctionDef, ast.AsyncFunctionDef))
            or (
                isinstance(parent, ast.If)
                and parent in tree.body
                and isinstance(parent.test, ast.Compare)
                and isinstance(parent.test.left, ast.Name)
                and parent.test.left.id == "__name__"
                and len(parent.test.ops) == len(parent.test.comparators) == 1
                and isinstance(parent.test.ops[0], ast.Eq)
                and isinstance(parent.test.comparators[0], ast.Constant)
                and parent.test.comparators[0].value == "__main__"
            )
        ):
            parent = parents.get(parent)
        return parent

    for call in (item for item in ast.walk(tree) if isinstance(item, ast.Call)):
        if not isinstance(call.func, ast.Attribute) or call.func.attr != "Resize" or not call.args:
            continue
        argument = call.args[0]
        if isinstance(argument, (ast.Tuple, ast.List)) and len(argument.elts) == 2:
            first, second = argument.elts
            name = first.id if isinstance(first, ast.Name) and isinstance(second, ast.Name) and first.id == second.id else None
        else:
            name = argument.id if isinstance(argument, ast.Name) else None
        scope = resize_scope(call)
        if name is None or scope is None or static_value(argument) is not None:
            continue
        local_sides: set[int] = set()
        for assignment in ast.walk(scope):
            if not isinstance(assignment, ast.Assign) or resize_scope(assignment) is not scope:
                continue
            resolved = static_value(assignment.value)
            if isinstance(resolved, (tuple, list)):
                for target in assignment.targets:
                    if isinstance(target, (ast.Tuple, ast.List)) and len(target.elts) == len(resolved):
                        for member, value in zip(target.elts, resolved):
                            if isinstance(member, ast.Name) and member.id == name and type(value) is int:
                                local_sides.add(value)
            elif type(resolved) is int:
                if any(isinstance(target, ast.Name) and target.id == name for target in assignment.targets):
                    local_sides.add(resolved)
        if local_sides and local_sides != {side}:
            return []

    torchvision_aliases = {
        alias.asname or "models"
        for statement in tree.body
        if isinstance(statement, ast.ImportFrom) and statement.module == "torchvision"
        for alias in statement.names if alias.name == "models"
    }
    torchvision_aliases.update(
        alias.asname
        for statement in tree.body
        if isinstance(statement, ast.Import)
        for alias in statement.names
        if alias.name == "torchvision.models" and alias.asname
    )
    torchvision_roots = {
        alias.asname or "torchvision"
        for statement in tree.body
        if isinstance(statement, ast.Import)
        for alias in statement.names
        if alias.name == "torchvision"
    }
    torchvision_roots.difference_update(
        node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del))
    )
    def candidate_names(node: ast.AST, context: ast.AST, depth: int = 0) -> list[str]:
        """Follow literal loop rows and top-level function arguments, never run code."""
        if depth >= 4:
            return []
        if isinstance(node, ast.Name):
            scope = context
            while scope is not None:
                if isinstance(scope, ast.For):
                    target = scope.target
                    index = None
                    if isinstance(target, ast.Name) and target.id == node.id:
                        index = -1
                    elif isinstance(target, (ast.Tuple, ast.List)):
                        index = next(
                            (i for i, item in enumerate(target.elts)
                             if isinstance(item, ast.Name) and item.id == node.id),
                            None,
                        )
                    if index is not None:
                        rows = static_value(scope.iter)
                        if rows is None and isinstance(scope.iter, ast.Name):
                            owner = parents.get(scope)
                            if isinstance(owner, (ast.FunctionDef, ast.AsyncFunctionDef, ast.If)):
                                assignments = [
                                    statement.value for statement in owner.body
                                    if isinstance(statement, ast.Assign)
                                    and statement.lineno < scope.lineno
                                    and any(
                                        isinstance(target, ast.Name)
                                        and target.id == scope.iter.id
                                        for target in statement.targets
                                    )
                                ]
                                if len(assignments) == 1:
                                    if index == -1 and isinstance(assignments[0], (ast.List, ast.Tuple)):
                                        mutation_scope = owner
                                        while not isinstance(mutation_scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
                                            mutation_scope = parents.get(mutation_scope)
                                            if mutation_scope is None:
                                                return []
                                        candidate_name = scope.iter.id
                                        for mutation in ast.walk(mutation_scope):
                                            if getattr(mutation, "lineno", scope.lineno) >= scope.lineno:
                                                continue
                                            if (
                                                isinstance(mutation, ast.Assign)
                                                and isinstance(mutation.value, ast.Name)
                                                and mutation.value.id == candidate_name
                                            ) or (
                                                isinstance(mutation, ast.Subscript)
                                                and isinstance(mutation.value, ast.Name)
                                                and mutation.value.id == candidate_name
                                                and isinstance(mutation.ctx, (ast.Store, ast.Del))
                                            ) or (
                                                isinstance(mutation, ast.Call)
                                                and any(isinstance(arg, ast.Name) and arg.id == candidate_name
                                                        for arg in (*mutation.args, *(kw.value for kw in mutation.keywords)))
                                            ):
                                                return []
                                        # Resolve a constructor-local candidate list through
                                        # its actual call sites. A parameter default alone is
                                        # not evidence when a caller overrides it dynamically.
                                        selected_names: list[str] = []
                                        for member in assignments[0].elts:
                                            resolved_names = candidate_names(member, member, depth + 1)
                                            if not resolved_names:
                                                return []
                                            selected_names.extend(resolved_names)
                                        for call in ast.walk(owner):
                                            if (not isinstance(call, ast.Call)
                                                    or getattr(call, "lineno", 0) >= scope.lineno
                                                    or not isinstance(call.func, ast.Attribute)
                                                    or not isinstance(call.func.value, ast.Name)
                                                    or call.func.value.id != scope.iter.id):
                                                continue
                                            if call.func.attr != "append" or len(call.args) != 1 or call.keywords:
                                                return []
                                            resolved_names = candidate_names(call.args[0], call, depth + 1)
                                            if not resolved_names:
                                                return []
                                            selected_names.extend(resolved_names)
                                        return list(dict.fromkeys(selected_names))
                                    rows = static_value(assignments[0])
                                    if rows is None and index >= 0 and isinstance(
                                        assignments[0], (ast.List, ast.Tuple)
                                    ):
                                        # A model-name column can be literal even when
                                        # another column contains dynamic weight enums.
                                        selected_rows = []
                                        for row in assignments[0].elts:
                                            if not isinstance(row, (ast.List, ast.Tuple)) or len(row.elts) <= index:
                                                return []
                                            value = static_value(row.elts[index])
                                            if not isinstance(value, str):
                                                return []
                                            selected_rows.append(value)
                                        return selected_rows
                        if (
                            rows is None
                            and isinstance(scope.iter, ast.Call)
                            and isinstance(scope.iter.func, ast.Name)
                            and scope.iter.func.id == "enumerate"
                            and len(scope.iter.args) == 1
                            and not scope.iter.keywords
                        ):
                            items = static_value(scope.iter.args[0])
                            if isinstance(items, (list, tuple)):
                                rows = list(enumerate(items))
                        if not isinstance(rows, (list, tuple)):
                            return []
                        values = [row if index == -1 else row[index]
                                  for row in rows
                                  if index == -1 or isinstance(row, (list, tuple)) and len(row) > index]
                        return [value for value in values if isinstance(value, str)]
                if isinstance(scope, ast.FunctionDef) and scope.name == "__init__":
                    owner_class = parents.get(scope)
                    if isinstance(owner_class, ast.ClassDef) and owner_class in tree.body:
                        parameters = scope.args.args[1:]
                        parameter_names = [argument.arg for argument in parameters]
                        if node.id in parameter_names:
                            parameter_index = parameter_names.index(node.id)
                            defaulted = parameters[-len(scope.args.defaults):] if scope.args.defaults else []
                            defaults = {
                                argument.arg: static_value(default)
                                for argument, default in zip(defaulted, scope.args.defaults)
                            }
                            constructor_calls = [
                                call for call in ast.walk(tree)
                                if isinstance(call, ast.Call)
                                and isinstance(call.func, ast.Name)
                                and call.func.id == owner_class.name
                            ]
                            resolved_values: list[str] = []
                            for call in constructor_calls:
                                passed = (
                                    call.args[parameter_index]
                                    if parameter_index < len(call.args)
                                    else next((item.value for item in call.keywords
                                               if item.arg == node.id), None)
                                )
                                values = (
                                    candidate_names(passed, call, depth + 1)
                                    if passed is not None else
                                    [defaults[node.id]] if isinstance(defaults.get(node.id), str) else []
                                )
                                if not values:
                                    return []
                                resolved_values.extend(values)
                            if constructor_calls:
                                return list(dict.fromkeys(resolved_values))
                            default = defaults.get(node.id)
                            return [default] if isinstance(default, str) else []
                if isinstance(scope, ast.FunctionDef) and scope in tree.body:
                    selected = gpu_branch_literal(node.id, scope, getattr(context, "lineno", 0))
                    if isinstance(selected, str):
                        return [selected]
                    parameters = [argument.arg for argument in scope.args.args]
                    if node.id in parameters:
                        index = parameters.index(node.id)
                        calls = [
                            call for call in ast.walk(tree)
                            if isinstance(call, ast.Call)
                            and isinstance(call.func, ast.Name)
                            and call.func.id == scope.name
                        ]
                        if calls:
                            values = []
                            for call in calls:
                                passed = (
                                    call.args[index]
                                    if index < len(call.args)
                                    else next((item.value for item in call.keywords
                                               if item.arg == node.id), None)
                                )
                                if passed is not None:
                                    values.extend(candidate_names(passed, call, depth + 1))
                            return values
                if isinstance(scope, ast.If) and scope in tree.body:
                    selected = gpu_branch_literal(node.id, scope, getattr(context, "lineno", 0))
                    if isinstance(selected, str):
                        return [selected]
                scope = parents.get(scope)
        value = static_value(node)
        return [value] if isinstance(value, str) else []

    constructor_names: dict[ast.Name, list[str]] = {}
    for statement in tree.body:
        if not isinstance(statement, ast.ClassDef):
            continue
        initializer = next(
            (member for member in statement.body if isinstance(member, ast.FunctionDef) and member.name == "__init__"),
            None,
        )
        if initializer is None:
            continue
        parameters = initializer.args.args[1:]
        for instance in ast.walk(tree):
            if not isinstance(instance, ast.Call) or not isinstance(instance.func, ast.Name) or instance.func.id != statement.name:
                continue
            arguments = {
                parameter.arg: candidate_names(value, instance)
                for parameter, value in zip(parameters, instance.args)
            }
            arguments.update({
                keyword.arg: candidate_names(keyword.value, instance)
                for keyword in instance.keywords if keyword.arg
            })
            if initializer.args.defaults:
                defaulted = parameters[-len(initializer.args.defaults):]
                for parameter, default in zip(defaulted, initializer.args.defaults):
                    if parameter.arg not in arguments:
                        value = static_value(default)
                        arguments[parameter.arg] = [value] if isinstance(value, str) else []
            for call in ast.walk(initializer):
                if (
                    isinstance(call, ast.Call)
                    and isinstance(call.func, ast.Attribute)
                    and isinstance(call.func.value, ast.Name)
                    and call.func.value.id == "timm"
                    and call.func.attr == "create_model"
                    and call.args
                    and isinstance(call.args[0], ast.Name)
                ):
                    resolved = arguments.get(call.args[0].id, [])
                    if resolved:
                        constructor_names.setdefault(call.args[0], []).extend(resolved)

    def helper_argument_values(passed: ast.AST, caller: ast.Call) -> list[str]:
        scope = parents.get(caller)
        while scope is not None and not isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
            scope = parents.get(scope)
        owner = parents.get(scope) if scope is not None else None
        if (
            isinstance(passed, ast.Name)
            and isinstance(scope, ast.FunctionDef)
            and scope.name == "__init__"
            and isinstance(owner, ast.ClassDef)
        ):
            parameters = [argument.arg for argument in scope.args.args[1:]]
            if passed.id in parameters:
                index = parameters.index(passed.id)
                instances = [
                    node for node in ast.walk(tree)
                    if isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == owner.name
                ]
                if instances:
                    values = []
                    for instance in instances:
                        argument = (
                            instance.args[index]
                            if index < len(instance.args)
                            else next(
                                (item.value for item in instance.keywords if item.arg == passed.id),
                                None,
                            )
                        )
                        if argument is None:
                            defaults_start = len(parameters) - len(scope.args.defaults)
                            if index >= defaults_start:
                                argument = scope.args.defaults[index - defaults_start]
                        value = static_value(argument) if argument is not None else None
                        if isinstance(value, str):
                            values.append(value)
                    return values
        return candidate_names(passed, caller)

    helper_names: dict[ast.Name, list[str]] = {}
    for function in tree.body:
        if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        parameters = [argument.arg for argument in function.args.args]
        for call in ast.walk(function):
            if not (
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Attribute)
                and isinstance(call.func.value, ast.Name)
                and call.func.value.id == "timm"
                and call.func.attr == "create_model"
                and call.args
                and isinstance(call.args[0], ast.Name)
                and call.args[0].id in parameters
            ):
                continue
            argument_name = call.args[0].id
            argument_index = parameters.index(argument_name)
            for caller in ast.walk(tree):
                if not (
                    isinstance(caller, ast.Call)
                    and isinstance(caller.func, ast.Name)
                    and caller.func.id == function.name
                ):
                    continue
                passed = (
                    caller.args[argument_index]
                    if argument_index < len(caller.args)
                    else next(
                        (item.value for item in caller.keywords if item.arg == argument_name),
                        None,
                    )
                )
                if passed is None:
                    continue
                resolved = helper_argument_values(passed, caller)
                if resolved:
                    helper_names.setdefault(call.args[0], []).extend(resolved)
    names: list[tuple[str, str]] = []

    def import_precedes_call_in_lexical_block(
        import_statement: ast.AST, call: ast.Call,
    ) -> bool:
        """Accept an import only when the call is in its later body path."""
        block = parents.get(import_statement)
        body = getattr(block, "body", ())
        if import_statement not in body:
            return False
        child: ast.AST | None = call
        while child is not None and parents.get(child) is not block:
            child = parents.get(child)
        return child in body and body.index(import_statement) < body.index(child)

    def direct_torchvision_factory(call: ast.Call) -> str | None:
        """Resolve a direct import without guessing through local shadowing."""
        if not isinstance(call.func, ast.Name):
            return None
        alias_name = call.func.id
        statement: ast.AST = call
        while statement in parents and not isinstance(statement, ast.stmt):
            statement = parents[statement]
        block = parents.get(statement)
        if block is None or statement not in getattr(block, "body", ()):
            return None
        preceding = block.body[:block.body.index(statement)]
        for candidate in reversed(preceding):
            if isinstance(candidate, ast.ImportFrom):
                for alias in candidate.names:
                    if (alias.asname or alias.name) == alias_name:
                        if candidate.module == "torchvision.models" and re.fullmatch(
                            r"[a-z][a-z0-9_]*", alias.name
                        ):
                            return alias.name
                        return None
            if any(
                isinstance(part, ast.Name)
                and isinstance(part.ctx, (ast.Store, ast.Del))
                and part.id == alias_name
                for part in ast.walk(candidate)
            ):
                return None
        # A module-level import is also visible inside a class method or a
        # helper. Reject any local binding, including a parameter or a later
        # assignment (which makes the name local throughout the function).
        ancestor = call
        while parents.get(ancestor) is not tree:
            ancestor = parents.get(ancestor)
            if ancestor is None:
                return None
            if isinstance(ancestor, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                arguments = ancestor.args
                if any(arg.arg == alias_name for arg in (
                    *arguments.posonlyargs, *arguments.args,
                    *arguments.kwonlyargs,
                    *((arguments.vararg,) if arguments.vararg else ()),
                    *((arguments.kwarg,) if arguments.kwarg else ()),
                )):
                    return None
            if isinstance(ancestor, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
                if any(
                    isinstance(part, ast.Name)
                    and isinstance(part.ctx, (ast.Store, ast.Del))
                    and part.id == alias_name
                    for part in ast.walk(ancestor)
                ):
                    return None
            if isinstance(ancestor, (ast.FunctionDef, ast.AsyncFunctionDef)):
                local_imports = [
                    (statement, alias)
                    for statement in ast.walk(ancestor)
                    if isinstance(statement, (ast.Import, ast.ImportFrom))
                    for alias in statement.names
                    if (alias.asname or alias.name.split(".")[0]) == alias_name
                ]
                if local_imports:
                    if len(local_imports) != 1:
                        return None
                    statement, alias = local_imports[0]
                    if not (
                        import_precedes_call_in_lexical_block(statement, call)
                        and isinstance(statement, ast.ImportFrom)
                        and statement.module == "torchvision.models"
                        and re.fullmatch(r"[a-z][a-z0-9_]*", alias.name)
                    ):
                        return None
                    return alias.name
        for candidate in reversed(tree.body[:tree.body.index(ancestor)]):
            if isinstance(candidate, ast.ImportFrom):
                for alias in candidate.names:
                    if (alias.asname or alias.name) == alias_name:
                        if candidate.module == "torchvision.models" and re.fullmatch(
                            r"[a-z][a-z0-9_]*", alias.name
                        ):
                            return alias.name
                        return None
            if any(
                isinstance(part, ast.Name)
                and isinstance(part.ctx, (ast.Store, ast.Del))
                and part.id == alias_name
                for part in ast.walk(candidate)
            ):
                return None
        return None

    def local_torchvision_module_factory(call: ast.Call) -> str | None:
        if not (
            isinstance(call.func, ast.Attribute)
            and isinstance(call.func.value, ast.Name)
            and re.fullmatch(r"[a-z][a-z0-9_]*", call.func.attr)
        ):
            return None
        alias_name = call.func.value.id
        scope = parents.get(call)
        while scope is not None and not isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
            scope = parents.get(scope)
        if scope is None or any(arg.arg == alias_name for arg in (
            *scope.args.posonlyargs, *scope.args.args, *scope.args.kwonlyargs,
            *((scope.args.vararg,) if scope.args.vararg else ()),
            *((scope.args.kwarg,) if scope.args.kwarg else ()),
        )):
            return None
        imports = [
            alias for statement in ast.walk(scope)
            if isinstance(statement, (ast.Import, ast.ImportFrom))
            for alias in statement.names
            if (alias.asname or alias.name.split(".")[0]) == alias_name
        ]
        if len(imports) != 1 or imports[0].name != "torchvision.models":
            return None
        if not any(
            isinstance(statement, ast.Import)
            and statement.lineno < call.lineno
            and imports[0] in statement.names
            for statement in scope.body
        ) or any(
            isinstance(item, ast.Name)
            and isinstance(item.ctx, (ast.Store, ast.Del))
            and item.id == alias_name
            for item in ast.walk(scope)
        ):
            return None
        return call.func.attr

    model_calls = sorted(
        (node for node in ast.walk(tree) if isinstance(node, ast.Call)),
        key=lambda node: (node.lineno, node.col_offset),
    )

    def constructed_dynamic_torchvision_factory(call: ast.Call) -> bool:
        if not (
            isinstance(call.func, ast.Name)
            and call.func.id == "getattr"
            and len(call.args) >= 2
            and isinstance(call.args[0], ast.Name)
            and call.args[0].id in torchvision_aliases
            and isinstance(call.args[1], ast.Name)
        ):
            return False
        parent = parents.get(call)
        if isinstance(parent, ast.Call) and parent.func is call:
            return True
        if not (
            isinstance(parent, ast.Assign)
            and parent.value is call
            and len(parent.targets) == 1
            and isinstance(parent.targets[0], ast.Name)
        ):
            return False
        block = parents.get(parent)
        if block is None or parent not in getattr(block, "body", ()):
            return False
        factory_name = parent.targets[0].id
        return any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == factory_name
            and node.lineno > parent.lineno
            for statement in block.body[block.body.index(parent) + 1:]
            for node in ast.walk(statement)
        )

    for node in model_calls:
        if constructed_dynamic_torchvision_factory(node):
            alternatives = candidate_names(node.args[1], node)
            if not alternatives or len(alternatives) > 4 or not all(
                re.fullmatch(r"[a-z][a-z0-9_]*", name) for name in alternatives
            ):
                return []
            names.extend(("torchvision", name) for name in alternatives)
            continue
        direct_factory = direct_torchvision_factory(node)
        if direct_factory is not None:
            names.append(("torchvision", direct_factory))
            continue
        local_factory = local_torchvision_module_factory(node)
        if local_factory is not None:
            names.append(("torchvision", local_factory))
            continue
        if not isinstance(node.func, ast.Attribute):
            continue
        if isinstance(node.func.value, ast.Name) and node.func.value.id in torchvision_aliases:
            if re.fullmatch(r"[a-z][a-z0-9_]*", node.func.attr):
                names.append(("torchvision", node.func.attr))
            continue
        if (
            isinstance(node.func.value, ast.Attribute)
            and node.func.value.attr == "models"
            and isinstance(node.func.value.value, ast.Name)
            and node.func.value.value.id in torchvision_roots
        ):
            if re.fullmatch(r"[a-z][a-z0-9_]*", node.func.attr):
                names.append(("torchvision", node.func.attr))
            continue
        if node.func.attr != "create_model" or not isinstance(node.func.value, ast.Name):
            continue
        if node.func.value.id != "timm" or not node.args:
            continue
        first = node.args[0]
        if isinstance(first, ast.Name) and first in constructor_names:
            names.extend(("timm", name) for name in constructor_names[first])
            continue
        if isinstance(first, ast.Name) and first in helper_names:
            names.extend(("timm", name) for name in helper_names[first])
            continue
        resolved = candidate_names(first, node)
        if resolved:
            names.extend(("timm", name) for name in resolved)
            continue
        candidate = first.value if isinstance(first, ast.Constant) else constants.get(first.id) if isinstance(first, ast.Name) else None
        if isinstance(candidate, str):
            names.append(("timm", candidate))
        elif isinstance(first, ast.Name):
            for key, value in constants.items():
                if "backbone" in key.lower() and isinstance(value, (list, tuple)):
                    names.extend(("timm", name) for name in value if isinstance(name, str))
                    break

    # Registry/introspection helpers return metadata, not trainable backbones.
    # Treating get_model_weights as a model makes torchvision.get_model fail
    # and incorrectly escalates an unsupported candidate into a backend outage.
    names = [(backend, name) for backend, name in names
             if not (backend == "torchvision" and name == "get_model_weights")]
    if not names:
        return []

    def probed_fallback_side(model_name: str) -> int | None:
        fixed_size = re.fullmatch(r"swin_.*_(\d{3,4})", model_name)
        if fixed_size is None:
            return None
        native_side = int(fixed_size.group(1))
        for probe in (item for item in ast.walk(tree) if isinstance(item, ast.Try)):
            probed_names = {
                argument.id
                for statement in probe.body
                for call in ast.walk(statement)
                if isinstance(call, ast.Call)
                and isinstance(call.func, ast.Attribute)
                and isinstance(call.func.value, ast.Name)
                and call.func.value.id == "torch"
                and call.func.attr == "zeros"
                for argument in call.args
                if isinstance(argument, ast.Name)
            }
            for handler in probe.handlers:
                for statement in handler.body:
                    if not isinstance(statement, ast.Assign):
                        continue
                    if any(
                        isinstance(target, ast.Name) and target.id in probed_names
                        for target in statement.targets
                    ) and static_value(statement.value) == native_side:
                        return native_side
        return None

    limit = positive_int("MAX_BACKBONES", "max_backbones")
    selected = list(dict.fromkeys(names))[: limit or 4]
    precision = "fp16_amp" if "autocast" in code else "fp32_ieee"
    cuda_autocast_dtypes: set[str] = set()
    for call in model_calls:
        if not (
            isinstance(call.func, ast.Attribute)
            and call.func.attr == "autocast"
            and isinstance(call.func.value, ast.Name)
            and call.func.value.id in torch_names
            and call.args
            and isinstance(call.args[0], ast.Constant)
            and call.args[0].value == "cuda"
        ):
            continue
        dtype = next((keyword.value for keyword in call.keywords
                      if keyword.arg == "dtype"), None)
        if isinstance(dtype, ast.Attribute) and isinstance(dtype.value, ast.Name) \
                and dtype.value.id in torch_names:
            cuda_autocast_dtypes.add(dtype.attr)
        elif dtype is not None:
            cuda_autocast_dtypes.add("unknown")
    if cuda_autocast_dtypes == {"bfloat16"}:
        precision = "bf16_amp"
    elif cuda_autocast_dtypes and cuda_autocast_dtypes != {"float16"}:
        # Both training and evaluation contexts may be present. Do not select
        # the smaller one merely because it appears anywhere in the source.
        precision = "fp32_ieee"

    timm_calls = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "timm"
        and node.func.attr == "create_model"
    ]
    declared_sizes: list[int | None] = []
    declared_dynamic: list[bool | None] = []
    declared_features: list[bool | None] = []
    per_model_options: dict[str, tuple[int | None, bool | None, bool | None]] = {}
    for call in timm_calls:
        keywords = {item.arg: static_value(item.value) for item in call.keywords}
        declared_size = keywords.get("img_size")
        size = (
            declared_size
            if type(declared_size) is int and 0 < declared_size <= 4096
            else None
        )
        declared_sizes.append(size)
        dynamic = keywords.get("dynamic_img_size")
        dynamic = dynamic if type(dynamic) is bool else None
        declared_dynamic.append(dynamic)
        features = keywords.get("features_only")
        features = features if type(features) is bool else None
        declared_features.append(features)
        if not call.args:
            continue
        first = call.args[0]
        call_names = (
            constructor_names.get(first) or helper_names.get(first)
            if isinstance(first, ast.Name) else None
        ) or candidate_names(first, call)
        for name in call_names:
            options = (size, dynamic, features)
            if name in per_model_options and per_model_options[name] != options:
                return []  # One model with conflicting explicit shapes cannot be reconstructed.
            per_model_options[name] = options
    common_timm_size = (
        declared_sizes[0]
        if declared_sizes and declared_sizes[0] is not None
        and all(value == declared_sizes[0] for value in declared_sizes)
        else None
    )
    common_dynamic = (
        declared_dynamic[0]
        if declared_dynamic and declared_dynamic[0] is not None
        and all(value == declared_dynamic[0] for value in declared_dynamic)
        else None
    )
    common_features = (
        declared_features[0]
        if declared_features and declared_features[0] is not None
        and all(value == declared_features[0] for value in declared_features)
        else None
    )

    member_sides: dict[str, int] = {}
    for loop in tree.body:
        if not isinstance(loop, ast.For) or not isinstance(loop.iter, ast.Name):
            continue
        if not isinstance(loop.target, (ast.Tuple, ast.List)) or len(loop.target.elts) != 2:
            continue
        model_var, size_var = loop.target.elts
        if not isinstance(model_var, ast.Name) or not isinstance(size_var, ast.Name):
            continue
        if "size" not in size_var.id.lower() and "resolution" not in size_var.id.lower():
            continue
        rows = constants.get(loop.iter.id)
        if not isinstance(rows, (list, tuple)):
            continue
        if not any(
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Name)
            and len(call.args) >= 2
            and isinstance(call.args[0], ast.Name)
            and call.args[0].id == model_var.id
            and isinstance(call.args[1], ast.Name)
            and call.args[1].id == size_var.id
            for statement in loop.body for call in ast.walk(statement)
        ):
            continue
        for row in rows:
            if (isinstance(row, (list, tuple)) and len(row) == 2
                    and isinstance(row[0], str) and type(row[1]) is int
                    and 0 < row[1] <= 4096):
                member_sides[row[0]] = row[1]

    def explicit_native_resize_side() -> int | None:
        """Use a literal model-native side only if every backbone call resizes to it."""

        if len(selected) != 1 or selected[0][0] != "timm":
            return None
        native_side = positive_int("NATIVE_SIZE")
        if native_side is None or sum(
            isinstance(statement, (ast.Assign, ast.AnnAssign))
            and any(isinstance(target, ast.Name) and target.id == "NATIVE_SIZE"
                    for target in (statement.targets if isinstance(statement, ast.Assign) else [statement.target]))
            for statement in tree.body
        ) != 1:
            return None

        def native_attr(node: ast.AST, receiver: str) -> bool:
            return (
                isinstance(node, ast.Attribute) and node.attr == "native_size"
                and isinstance(node.value, ast.Name) and node.value.id == receiver
            )

        owners = []
        for owner in (item for item in tree.body if isinstance(item, ast.ClassDef)):
            init = next((item for item in owner.body
                         if isinstance(item, ast.FunctionDef) and item.name == "__init__"), None)
            if init is None:
                continue
            args = init.args.args
            defaulted = dict(zip(args[-len(init.args.defaults):], init.args.defaults)) if init.args.defaults else {}
            native_arg = next((arg for arg in args if arg.arg == "native_size"), None)
            if native_arg is None or static_value(defaulted.get(native_arg, ast.Constant(None))) != native_side:
                continue
            bindings = [item for item in ast.walk(tree)
                        if isinstance(item, ast.Attribute) and isinstance(item.ctx, (ast.Store, ast.Del))
                        and native_attr(item, "self")]
            if len(bindings) != 1 or not any(
                isinstance(item, ast.Assign)
                and any(native_attr(target, "self") for target in item.targets)
                and isinstance(item.value, ast.Name) and item.value.id == "native_size"
                for item in init.body
            ):
                continue
            if not any(
                isinstance(item, ast.Assign)
                and any(isinstance(target, ast.Attribute) and target.attr == "backbone"
                        and isinstance(target.value, ast.Name) and target.value.id == "self"
                        for target in item.targets)
                and isinstance(item.value, ast.Call)
                and isinstance(item.value.func, ast.Attribute)
                and isinstance(item.value.func.value, ast.Name)
                and item.value.func.value.id == "timm" and item.value.func.attr == "create_model"
                for item in ast.walk(init)
            ):
                continue
            if any(
                isinstance(item, ast.Call) and isinstance(item.func, ast.Name)
                and item.func.id == owner.name and (item.args or item.keywords)
                for item in ast.walk(tree)
            ):
                continue
            owners.append(owner)
        if len(owners) != 1:
            return None

        backbone_calls = [item for item in ast.walk(tree)
                          if isinstance(item, ast.Call) and isinstance(item.func, ast.Attribute)
                          and item.func.attr == "backbone"
                          and isinstance(item.func.value, ast.Name)]
        if not backbone_calls:
            return None

        def guarded_resize_before(
            statements: list[ast.stmt], receiver: str, image: str, before_line: int
        ) -> bool:
            def image_dimension_mismatch(test: ast.AST) -> bool:
                if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.Or):
                    return all(image_dimension_mismatch(value) for value in test.values)
                if not (isinstance(test, ast.Compare) and len(test.ops) == 1
                        and isinstance(test.ops[0], ast.NotEq)
                        and len(test.comparators) == 1):
                    return False
                left, right = test.left, test.comparators[0]
                other = right if native_attr(left, receiver) else left if native_attr(right, receiver) else None
                return other is not None and any(
                    isinstance(part, ast.Attribute) and part.attr == "shape"
                    and isinstance(part.value, ast.Name) and part.value.id == image
                    for part in ast.walk(other)
                )

            return any(
                isinstance(guard, ast.If)
                and getattr(guard, "lineno", 0) < before_line
                and image_dimension_mismatch(guard.test)
                and any(
                    isinstance(statement, ast.Assign)
                    and len(statement.targets) == 1
                    and isinstance(statement.targets[0], ast.Name)
                    and statement.targets[0].id == image
                    and isinstance(statement.value, ast.Call)
                    and isinstance(statement.value.func, ast.Attribute)
                    and statement.value.func.attr == "interpolate"
                    and statement.value.args and isinstance(statement.value.args[0], ast.Name)
                    and statement.value.args[0].id == image
                    and any(keyword.arg == "size" and isinstance(keyword.value, (ast.Tuple, ast.List))
                            and len(keyword.value.elts) == 2
                            and all(native_attr(part, receiver) for part in keyword.value.elts)
                            for keyword in statement.value.keywords)
                    for statement in guard.body
                )
                for top_level in statements for guard in ast.walk(top_level)
            )

        owner = owners[0]

        def native_resized_view(scope: ast.FunctionDef | ast.AsyncFunctionDef,
                                receiver: str, image: str, before_line: int) -> bool:
            bindings = [statement for statement in ast.walk(scope)
                        if isinstance(statement, ast.Assign)
                        and any(isinstance(target, ast.Name) and target.id == image
                                for target in statement.targets)]
            if len(bindings) != 1:
                return False
            binding = bindings[0]
            value = binding.value
            if not (binding.lineno < before_line and isinstance(value, ast.Call)
                    and isinstance(value.func, ast.Attribute)
                    and isinstance(value.func.value, ast.Name)
                    and value.func.value.id == receiver and value.func.attr == "_make_view"
                    and value.args and isinstance(value.args[0], ast.Name)):
                return False
            helpers = [method for method in owner.body
                       if isinstance(method, ast.FunctionDef) and method.name == "_make_view"]
            if len(helpers) != 1:
                return False
            helper = helpers[0]
            input_name = value.args[0].id
            helper_image = helper.args.args[1].arg if len(helper.args.args) > 1 else None
            if input_name is None or helper_image is None:
                return False
            returns = [node for node in ast.walk(helper) if isinstance(node, ast.Return)]
            if (len(returns) != 1 or helper.body[-1] is not returns[0]
                    or not isinstance(returns[0].value, ast.Name)
                    or returns[0].value.id != helper_image):
                return False
            return guarded_resize_before(
                helper.body, receiver, helper_image, returns[0].lineno
            )

        for call in backbone_calls:
            receiver = call.func.value.id
            image = call.args[0].id if call.args and isinstance(call.args[0], ast.Name) else None
            scope = parents.get(call)
            while scope is not None and not isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
                scope = parents.get(scope)
            if image is None or scope is None:
                return None
            if not (guarded_resize_before(scope.body, receiver, image, call.lineno)
                    or native_resized_view(scope, receiver, image, call.lineno)):
                return None
        return native_side

    native_resize_side = explicit_native_resize_side()

    def explicit_backbone_loader_batch() -> tuple[bool, int | None]:
        """Prefer a proven backbone input loader over an unrelated head batch."""

        # A TorchVision/timm fallback for the same named backbone shares the
        # image loader; unrelated model alternatives still need separate proof.
        if len({name for _library, name in selected}) != 1:
            return False, None
        backbone_methods = {
            method.name
            for owner in tree.body if isinstance(owner, ast.ClassDef)
            for initializer in owner.body
            if isinstance(initializer, ast.FunctionDef) and initializer.name == "__init__"
            and any(
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Attribute)
                and isinstance(call.func.value, ast.Name)
                and call.func.value.id == "timm"
                and call.func.attr == "create_model"
                for call in ast.walk(initializer)
            )
            for method in owner.body if isinstance(method, ast.FunctionDef)
            if any(
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Attribute)
                and isinstance(call.func.value, ast.Name)
                and call.func.value.id == "self"
                and call.func.attr == "backbone"
                for call in ast.walk(method)
            )
        }
        partial_backbone_methods = {
            method.name
            for owner in tree.body if isinstance(owner, ast.ClassDef)
            for initializer in owner.body
            if isinstance(initializer, ast.FunctionDef) and initializer.name == "__init__"
            and any(
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Attribute)
                and isinstance(call.func.value, ast.Name)
                and call.func.value.id == "timm"
                and call.func.attr == "create_model"
                for call in ast.walk(initializer)
            )
            for method in owner.body if isinstance(method, ast.FunctionDef)
            if any(
                isinstance(call, ast.Call)
                and any(
                    isinstance(part, ast.Attribute)
                    and part.attr == "backbone"
                    and isinstance(part.value, ast.Name)
                    and part.value.id == "self"
                    and call.func is not part
                    for part in ast.walk(call.func)
                )
                for call in ast.walk(method)
            )
        }
        values: list[int] = []
        loader_backbone_calls: set[ast.Call] = set()
        for function in tree.body:
            if not isinstance(function, ast.FunctionDef):
                continue
            parameters = [argument.arg for argument in function.args.args]
            for assignment in ast.walk(function):
                if not (
                    isinstance(assignment, ast.Assign)
                    and len(assignment.targets) == 1
                    and isinstance(assignment.targets[0], ast.Name)
                    and isinstance(assignment.value, ast.Call)
                    and isinstance(assignment.value.func, ast.Name)
                    and assignment.value.func.id == "DataLoader"
                ):
                    continue
                loader_name = assignment.targets[0].id
                loops = [
                    loop for loop in ast.walk(function)
                    if isinstance(loop, ast.For)
                    and isinstance(loop.iter, ast.Name) and loop.iter.id == loader_name
                ]
                if any(
                    isinstance(call, ast.Call)
                    and isinstance(call.func, ast.Attribute)
                    and isinstance(call.func.value, ast.Name)
                    and call.func.value.id in parameters
                    and call.func.attr in partial_backbone_methods
                    for loop in loops for call in ast.walk(loop)
                ):
                    return True, None
                if not any(
                    isinstance(call, ast.Call)
                    and isinstance(call.func, ast.Attribute)
                    and isinstance(call.func.value, ast.Name)
                    and call.func.value.id in parameters
                    and call.func.attr in backbone_methods | {"backbone"}
                    for loop in loops for call in ast.walk(loop)
                ):
                    continue
                loader_backbone_calls.update(
                    call for loop in loops for call in ast.walk(loop)
                    if isinstance(call, ast.Call)
                    and isinstance(call.func, ast.Attribute)
                    and isinstance(call.func.value, ast.Name)
                    and call.func.value.id in parameters
                    and call.func.attr in backbone_methods | {"backbone"}
                )
                declared = [item.value for item in assignment.value.keywords
                            if item.arg == "batch_size"]
                if len(declared) != 1:
                    return True, None
                expression = declared[0]
                if isinstance(expression, ast.Name) and expression.id in parameters:
                    index = parameters.index(expression.id)
                    defaults_start = len(parameters) - len(function.args.defaults)
                    if index < defaults_start:
                        return True, None
                    default = static_value(function.args.defaults[index - defaults_start])
                    callers = [
                        call for call in ast.walk(tree)
                        if isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                        and call.func.id == function.name
                    ]
                    if not callers or any(
                        isinstance(item, ast.Name)
                        and isinstance(item.ctx, (ast.Store, ast.Del))
                        and item.id == expression.id
                        for item in ast.walk(function)
                    ):
                        return True, None
                    for caller in callers:
                        passed = (
                            caller.args[index] if index < len(caller.args) else
                            next((item.value for item in caller.keywords
                                  if item.arg == expression.id), None)
                        )
                        resolved = static_value(passed) if passed is not None else default
                        if type(resolved) is not int or not 0 < resolved <= 4096:
                            return True, None
                        values.append(resolved)
                else:
                    resolved = static_value(expression)
                    if resolved is None and isinstance(expression, ast.IfExp):
                        alternatives = (
                            static_value(expression.body), static_value(expression.orelse),
                        )
                        if all(type(value) is int and 0 < value <= 4096
                               for value in alternatives):
                            # Either branch can feed the backbone; the larger
                            # literal is a safe memory-side batch bound.
                            resolved = max(int(value) for value in alternatives)
                    if isinstance(expression, ast.Name) and resolved is None:
                        resolved = local_batch_int(expression.id, function, assignment.lineno)
                    if type(resolved) is not int or not 0 < resolved <= 4096:
                        return True, None
                    values.append(resolved)
        if not values:
            return False, None
        if any(
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and isinstance(call.func.value, ast.Name)
            and call.func.value.id != "self"
            and call.func.attr in backbone_methods | {"backbone"}
            and call not in loader_backbone_calls
            for call in ast.walk(tree)
        ):
            return True, None
        return True, values[0] if len(set(values)) == 1 else None

    has_backbone_loader, backbone_loader_batch = explicit_backbone_loader_batch()
    if has_backbone_loader and backbone_loader_batch is None:
        return []
    if backbone_loader_batch is not None:
        batch = backbone_loader_batch
    effective_sides = {
        (library, name): (probed_fallback_side(name) if library == "timm" else None)
        or (per_model_options.get(name, (None, None))[0] if library == "timm" else None)
        or (common_timm_size if library == "timm" else None)
        or native_resize_side
        or member_sides.get(name) or side
        for library, name in selected
    }
    if crop_sides and any(set(crop_sides) != {effective_side}
                          for effective_side in effective_sides.values()):
        # A final crop defines its output side.  An unrelated global cache
        # size must not silently stand in for the backbone's actual input.
        return []

    def factory_source(library: str, name: str) -> str:
        if library == "timm":
            model_size, model_dynamic, model_features = per_model_options.get(
                name, (common_timm_size, common_dynamic, common_features)
            )
            size_option = f", img_size={model_size}" if model_size else ""
            dynamic_option = (
                f", dynamic_img_size={model_dynamic}"
                if model_dynamic is not None else ""
            )
            output_option = ", features_only=True" if model_features is True else ", num_classes=0"
            return (
                "import timm\n"
                "def lightning_backbone():\n"
                f"    return timm.create_model({name!r}, pretrained=False{output_option}"
                f"{size_option}{dynamic_option})\n"
            )
        return (
            "import torch\n"
            "import torchvision.models\n"
            "def lightning_backbone():\n"
            f"    model = torchvision.models.get_model({name!r}, weights=None)\n"
            "    if hasattr(model, 'classifier'):\n"
            "        model.classifier = torch.nn.Identity()\n"
            "    if hasattr(model, 'fc'):\n"
            "        model.fc = torch.nn.Identity()\n"
            "    return model\n"
        )

    return [
        BackboneSpec(
            model_name=name,
            input_shapes=[[batch, 3, effective_sides[(library, name)], effective_sides[(library, name)]]],
            precision=precision,
            source=factory_source(library, name),
            scope=f"{library}_backbone_only",
        )
        for library, name in selected
    ]


class CandidatePredictor:
    """Run the pinned pretrained student on reconstructed candidate backbones.

    The extracted source contains a model factory only; arbitrary candidate
    training code is never imported by PerfSeer. Unsupported candidates are
    reported explicitly so the scheduler can use its exclusive fallback.
    """

    def __init__(self, workspace: Path) -> None:
        self.workspace = Path(workspace).resolve()
        self.student_dir = Path(__file__).resolve().parents[2] / "PerfSeer-predictor" / "student"
        self.artifact = Path(os.environ.get("LIGHTNING_PREDICTOR_ARTIFACT", str(self.student_dir / "student_A10.pt")))
        self._model = None
        self._prediction_cache: dict[tuple, dict[str, float]] = {}

    def _backend(self):
        if self._model is None:
            if not self.artifact.is_file():
                raise FileNotFoundError(f"PerfSeer pretrained artifact missing: {self.artifact}")
            spec = importlib.util.spec_from_file_location("lightning_perfseer_predict", self.student_dir / "predict.py")
            if spec is None or spec.loader is None:
                raise ImportError("Cannot load PerfSeer student predictor")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            self._model = module.SeerPredictor(self.artifact)
        return self._model

    def inspect_candidate(self, code: str, node_id: str) -> dict[str, float]:
        safe_id = re.sub(r"[^A-Za-z0-9_-]", "_", str(node_id))
        report_dir = self.workspace / "working" / "predictor"
        report_dir.mkdir(parents=True, exist_ok=True)
        report_path = report_dir / f"result_{safe_id}.json"
        try:
            specs = extract_timm_backbones(code)
            if not specs:
                raise PredictionUnsupportedCandidate("no supported model backbone and input shape could be inferred")
            backend = self._backend()
            reports: list[dict] = []
            for index, model in enumerate(specs):
                if not re.fullmatch(r"[A-Za-z0-9_.-]{1,120}", model.model_name):
                    raise PredictionUnsupportedCandidate(f"unsupported model identifier: {model.model_name!r}")
                source = report_dir / f"candidate_{safe_id}_{index}.py"
                source.write_text(model.source, encoding="utf-8")
                cache_key = (
                    str(self.artifact),
                    model.source,
                    tuple(tuple(shape) for shape in model.input_shapes),
                    model.precision,
                )
                cached = self._prediction_cache.get(cache_key)
                try:
                    prediction = cached if cached is not None else backend.predict_source(
                        str(source), "lightning_backbone", model.input_shapes, model.precision
                    )
                except RuntimeError as exc:
                    detail = str(exc)
                    # The pinned student converter may reject a valid candidate
                    # because its FX operator vocabulary is incomplete. That
                    # is unsupported prediction coverage, not a backend outage:
                    # execute the candidate through the exclusive fallback.
                    if type(exc).__name__ == "UnsupportedOpError" and type(exc).__module__ == "converter":
                        raise PredictionUnsupportedCandidate(
                            f"candidate model {model.model_name!r} uses an unsupported Predictor operation: {detail}"
                        ) from exc
                    if (
                        "failed to trace and shape-propagate" in detail
                        and "symbolically traced variables cannot be used as inputs to control flow" in detail
                    ):
                        raise PredictionUnsupportedCandidate(
                            f"candidate model {model.model_name!r} cannot be symbolically traced: {detail}"
                        ) from exc
                    mismatch = re.search(r"Input (?:height|width).*doesn't match model[^\n]*", detail)
                    if "failed to trace and shape-propagate" in detail and mismatch:
                        raise PredictionUnsupportedCandidate(
                            f"candidate model {model.model_name!r} rejects its declared input shape "
                            f"{model.input_shapes}: {mismatch.group(0)}"
                        ) from exc
                    raise
                if not isinstance(prediction, dict) or not prediction:
                    raise ValueError("PerfSeer returned an empty prediction")
                numeric = {str(key): float(value) for key, value in prediction.items()}
                if any(not math.isfinite(value) or value < 0 for value in numeric.values()):
                    raise ValueError("PerfSeer returned a non-finite or negative value")
                if cached is None:
                    self._prediction_cache[cache_key] = numeric
                reports.append({
                    "model": model.model_name,
                    "scope": model.scope,
                    "input_shapes": model.input_shapes,
                    "precision": model.precision,
                    "prediction": numeric,
                })
            summary = {
                key: max(report["prediction"].get(key, 0.0) for report in reports)
                for key in reports[0]["prediction"]
            }
            report_path.write_text(json.dumps({
                "node_id": str(node_id),
                "artifact": str(self.artifact),
                "artifact_sha256": hashlib.sha256(self.artifact.read_bytes()).hexdigest(),
                "scope": "timm_backbone_only",
                "models": reports,
                "summary": summary,
            }, indent=2, sort_keys=True), encoding="utf-8")
            return summary
        except Exception as exc:
            report_path.write_text(json.dumps({
                "node_id": str(node_id),
                "error": f"{type(exc).__name__}: {exc}",
            }, indent=2), encoding="utf-8")
            error_type = (
                PredictionUnsupportedCandidate
                if isinstance(exc, (PredictionUnsupportedCandidate, SyntaxError))
                else PredictionUnavailable
            )
            raise error_type(f"PerfSeer prediction unavailable for node {node_id}: {exc}; report {report_path}") from exc


def prediction_resource_requirements(prediction: dict[str, float]) -> ResourceRequirements:
    """Expose A10 transfer estimates to the planner without claiming a safe peak."""
    values = [float(prediction[key]) for key in ("train_mem", "infer_mem") if key in prediction]
    if not values or any(not math.isfinite(value) or value <= 0 for value in values):
        raise ValueError("PerfSeer GPU-memory estimate is missing or invalid")
    return ResourceRequirements(requires_gpu=True, estimated_avg_vram_mb=math.ceil(max(values)))
