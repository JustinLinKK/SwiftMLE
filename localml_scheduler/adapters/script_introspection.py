"""Lightweight introspection for generated MLEvolve training scripts."""

from __future__ import annotations

import ast
import re
import logging
from dataclasses import asdict, dataclass, field
from hashlib import sha1
from typing import Any

logger = logging.getLogger("MLEvolve")


BATCH_PARAM_NAMES = (
    "BS",
    "BATCH_SIZE",
    "batch_size",
    "train_batch_size",
    "eval_batch_size",
    "per_device_train_batch_size",
    "per_device_eval_batch_size",
    "BASE_BATCH_SIZE",
    "PHYSICAL_BATCH_SIZE",
    "TRAIN_BATCH_SIZE",
)

EPOCH_PARAM_NAMES = (
    "EPOCHS",
    "N_EPOCHS",
    "NUM_EPOCHS",
    "TOTAL_EPOCHS",
    "MAX_EPOCHS",
    "PLANNED_EPOCHS",
    "epochs",
    "num_epochs",
    "max_epochs",
    "planned_epochs",
)

RESOLUTION_PARAM_NAMES = (
    "IMG_SIZE",
    "IMAGE_SIZE",
    "INPUT_SIZE",
    "RESOLUTION",
    "img_size",
    "image_size",
    "input_size",
    "resize_size",
)

FOLD_PARAM_NAMES = (
    "N_FOLDS",
    "NUM_FOLDS",
    "K_FOLDS",
    "n_folds",
    "num_folds",
    "fold_count",
)

ENSEMBLE_PARAM_NAMES = (
    "ENSEMBLE_SIZE",
    "NUM_MODELS",
    "N_MODELS",
    "ensemble_count",
    "num_models",
)

TTA_PARAM_NAMES = (
    "TTA_STEPS",
    "TTA_COUNT",
    "N_TTA",
    "tta_steps",
    "tta_count",
    "num_tta",
)

MODEL_PARAM_NAMES = (
    "MODEL_NAME",
    "model_name",
    "BACKBONE",
    "backbone",
    "MODEL",
    "model_id",
    "checkpoint",
    "CHECKPOINT",
)

MODEL_FAMILY_PARAM_NAMES = (
    "MODEL_FAMILY",
    "model_family",
    "SCHEDULER_MODEL_FAMILY",
    "scheduler_model_family",
)

MODEL_BRANCH_PARAM_NAMES = (
    "MODEL_BRANCH",
    "model_branch",
    "BRANCH_NAME",
    "branch_name",
    "SCHEDULER_BRANCH_NAME",
    "scheduler_branch_name",
)

PRECISION_PARAM_NAMES = (
    "PRECISION",
    "PRECISION_MODE",
    "AMP_DTYPE",
    "DTYPE",
    "precision",
    "precision_mode",
    "amp_dtype",
    "dtype",
)

LEARNING_RATE_PARAM_NAMES = (
    "LR",
    "LEARNING_RATE",
    "learning_rate",
    "lr",
)

WEIGHT_DECAY_PARAM_NAMES = (
    "WEIGHT_DECAY",
    "weight_decay",
)

GRADIENT_ACCUMULATION_PARAM_NAMES = (
    "GRADIENT_ACCUMULATION_STEPS",
    "GRAD_ACCUM_STEPS",
    "ACCUMULATION_STEPS",
    "gradient_accumulation_steps",
    "grad_accum_steps",
    "accumulation_steps",
)

WARMUP_STEPS_PARAM_NAMES = (
    "WARMUP_STEPS",
    "NUM_WARMUP_STEPS",
    "warmup_steps",
    "num_warmup_steps",
)

SCHEDULER_TOTAL_STEPS_PARAM_NAMES = (
    "TOTAL_TRAINING_STEPS",
    "NUM_TRAINING_STEPS",
    "MAX_TRAINING_STEPS",
    "total_training_steps",
    "num_training_steps",
    "max_training_steps",
)

QUALITY_SAFE_BATCH_PARAM_NAMES = (
    "QUALITY_SAFE_PHYSICAL_BATCH_SIZES",
    "quality_safe_physical_batch_sizes",
)

LEARNING_RATE_SCALING_POLICY_PARAM_NAMES = (
    "BATCH_LR_SCALING_POLICY",
    "batch_lr_scaling_policy",
)

NUM_WORKERS_PARAM_NAMES = (
    "NUM_WORKERS",
    "DATALOADER_WORKERS",
    "num_workers",
    "dataloader_workers",
)

RANDOM_SEED_PARAM_NAMES = (
    "SEED",
    "RANDOM_SEED",
    "seed",
    "random_seed",
)

_FLOAT_LITERAL = r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"

_BATCH_PARAM_PATTERN = re.compile(
    rf"\b(?:{'|'.join(re.escape(name) for name in BATCH_PARAM_NAMES)})\b\s*=\s*(\d+)"
)
_EPOCH_PARAM_PATTERN = re.compile(
    rf"\b(?:{'|'.join(re.escape(name) for name in EPOCH_PARAM_NAMES)})\b"
    r"(?:\s*:\s*[^=,\n]+)?\s*=\s*(\d+)"
)
_EPOCH_DICT_LITERAL_PATTERN = re.compile(
    rf"['\"](?:{'|'.join(re.escape(name) for name in EPOCH_PARAM_NAMES)})['\"]\s*:\s*(\d+)"
)
_ARGPARSE_EPOCH_DEFAULT_PATTERN = re.compile(
    r"\.add_argument\(\s*['\"]--(?:epochs|num[-_]epochs|max[-_]epochs)['\"][^\n]*?\bdefault\s*=\s*(\d+)"
)
_STAGED_EPOCH_NAME_PATTERN = re.compile(
    r"^(?:(?:NUM_)?EPOCHS?_STAGE\d+|STAGE\d+_EPOCHS?)$", re.IGNORECASE
)
_RESOLUTION_TUPLE_PATTERN = re.compile(
    rf"\b(?:{'|'.join(re.escape(name) for name in RESOLUTION_PARAM_NAMES)})\b\s*=\s*\(?\s*(\d+)\s*,\s*(\d+)"
)
_RESOLUTION_SINGLE_PATTERN = re.compile(
    rf"\b(?:{'|'.join(re.escape(name) for name in RESOLUTION_PARAM_NAMES)})\b\s*=\s*(\d+)"
)
_TORCHVISION_GEOMETRY_PATTERN = re.compile(
    r"\b(?:[A-Za-z_][\w]*\.)?(?:Resize|CenterCrop)\s*\(\s*"
    r"(?:\(\s*(\d+)\s*,\s*(\d+)\s*\)|(\d+))"
)
_FOLD_PARAM_PATTERN = re.compile(
    rf"\b(?:{'|'.join(re.escape(name) for name in FOLD_PARAM_NAMES)})\b\s*=\s*(\d+)"
)
_ENSEMBLE_PARAM_PATTERN = re.compile(
    rf"\b(?:{'|'.join(re.escape(name) for name in ENSEMBLE_PARAM_NAMES)})\b\s*=\s*(\d+)"
)
_TTA_PARAM_PATTERN = re.compile(
    rf"\b(?:{'|'.join(re.escape(name) for name in TTA_PARAM_NAMES)})\b\s*=\s*(\d+)"
)
_TTA_BOOL_PATTERN = re.compile(r"\b(?:USE_TTA|use_tta|tta)\b\s*=\s*True\b")
_MODEL_PARAM_PATTERN = re.compile(
    rf"\b(?:{'|'.join(re.escape(name) for name in MODEL_PARAM_NAMES)})\b\s*=\s*['\"]([^'\"]+)['\"]"
)
_MODEL_FAMILY_PARAM_PATTERN = re.compile(
    rf"\b(?:{'|'.join(re.escape(name) for name in MODEL_FAMILY_PARAM_NAMES)})\b\s*=\s*['\"]([^'\"]+)['\"]"
)
_MODEL_BRANCH_PARAM_PATTERN = re.compile(
    rf"\b(?:{'|'.join(re.escape(name) for name in MODEL_BRANCH_PARAM_NAMES)})\b\s*=\s*['\"]([^'\"]+)['\"]"
)
_PRECISION_STRING_PATTERN = re.compile(
    rf"\b(?:{'|'.join(re.escape(name) for name in PRECISION_PARAM_NAMES)})\b\s*=\s*['\"]([^'\"]+)['\"]",
    re.IGNORECASE,
)
_PRECISION_TORCH_DTYPE_PATTERN = re.compile(
    rf"\b(?:{'|'.join(re.escape(name) for name in PRECISION_PARAM_NAMES)})\b\s*=\s*torch\.(bfloat16|float16|float32)",
    re.IGNORECASE,
)
_AUTOCAST_DTYPE_PATTERN = re.compile(
    r"autocast\([^\)]*dtype\s*=\s*torch\.(bfloat16|float16|float32)",
    re.IGNORECASE,
)
_LEARNING_RATE_PARAM_PATTERN = re.compile(
    rf"\b(?:{'|'.join(re.escape(name) for name in LEARNING_RATE_PARAM_NAMES)})\b\s*=\s*{_FLOAT_LITERAL}"
)
_WEIGHT_DECAY_PARAM_PATTERN = re.compile(
    rf"\b(?:{'|'.join(re.escape(name) for name in WEIGHT_DECAY_PARAM_NAMES)})\b\s*=\s*{_FLOAT_LITERAL}"
)
_GRADIENT_ACCUMULATION_PARAM_PATTERN = re.compile(
    rf"\b(?:{'|'.join(re.escape(name) for name in GRADIENT_ACCUMULATION_PARAM_NAMES)})\b\s*=\s*(\d+)"
)
_WARMUP_STEPS_PARAM_PATTERN = re.compile(
    rf"\b(?:{'|'.join(re.escape(name) for name in WARMUP_STEPS_PARAM_NAMES)})\b\s*=\s*(\d+)"
)
_SCHEDULER_TOTAL_STEPS_PARAM_PATTERN = re.compile(
    rf"\b(?:{'|'.join(re.escape(name) for name in SCHEDULER_TOTAL_STEPS_PARAM_NAMES)})\b\s*=\s*(\d+)"
)
_QUALITY_SAFE_BATCH_PARAM_PATTERN = re.compile(
    rf"\b(?:{'|'.join(re.escape(name) for name in QUALITY_SAFE_BATCH_PARAM_NAMES)})\b\s*=\s*[\[\(]([^\]\)]*)[\]\)]"
)
_LEARNING_RATE_SCALING_POLICY_PATTERN = re.compile(
    rf"\b(?:{'|'.join(re.escape(name) for name in LEARNING_RATE_SCALING_POLICY_PARAM_NAMES)})\b\s*=\s*['\"](fixed|linear|sqrt|square_root)['\"]",
    re.IGNORECASE,
)
_NUM_WORKERS_PARAM_PATTERN = re.compile(
    rf"\b(?:{'|'.join(re.escape(name) for name in NUM_WORKERS_PARAM_NAMES)})\b\s*=\s*(\d+)"
)
_RANDOM_SEED_PARAM_PATTERN = re.compile(
    rf"\b(?:{'|'.join(re.escape(name) for name in RANDOM_SEED_PARAM_NAMES)})\b\s*=\s*(\d+)"
)
_BATCH_PROBE_NORMALIZE_PATTERNS = (
    rf"(\b(?:{'|'.join(re.escape(name) for name in BATCH_PARAM_NAMES)})\b\s*=\s*)([^,\n\)]*)",
)
_BATCH_PROBE_ENABLE_PATTERN = re.compile(
    rf"\b(?:{'|'.join(re.escape(name) for name in BATCH_PARAM_NAMES)})\b"
)

_NON_TRAIN_BATCH_TOKENS = ("eval", "valid", "val_", "test", "predict", "infer", "submission")
_TRAIN_ROLE_TOKENS = ("train", "training")
_NON_TRAIN_ROLE_TOKENS = ("valid", "validation", "val", "test", "predict", "inference", "submission")


@dataclass(frozen=True, slots=True)
class TrainingBatchSite:
    """A statically proven training-loader batch argument."""

    lineno: int
    col_offset: int
    argument: str
    expression: str


@dataclass(frozen=True, slots=True)
class TrainingBatchContract:
    """Static contract used to decide whether scheduler batch probing is safe."""

    initial_batch_size: int | None = None
    minimum_batch_size: int = 1
    batch_symbols: tuple[str, ...] = ()
    train_sites: tuple[TrainingBatchSite, ...] = ()
    confidence: str = "unsupported"
    unsupported_reason: str | None = None
    diagnostics: tuple[str, ...] = ()

    @property
    def supported(self) -> bool:
        return self.confidence == "high" and self.initial_batch_size is not None and bool(self.train_sites)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["supported"] = self.supported
        return payload


def _name_looks_like_train_batch(name: str) -> bool:
    lowered = str(name or "").lower()
    if "batch" not in lowered:
        return False
    return not any(token in lowered for token in _NON_TRAIN_BATCH_TOKENS)


def _assignment_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
        return node.targets[0].id
    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        return node.target.id
    return None


def _assignment_value(node: ast.AST) -> ast.expr | None:
    if isinstance(node, (ast.Assign, ast.AnnAssign)):
        return node.value
    return None


def _safe_unparse(node: ast.AST | None) -> str | None:
    if node is None:
        return None
    try:
        return ast.unparse(node)
    except Exception:
        return None


def _literal_key(node: ast.AST | None) -> str | int | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (str, int)):
        return node.value
    return None


def _assignment_target_key(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, (ast.Attribute, ast.Subscript)):
        return _safe_unparse(node)
    return None


def _collect_class_attribute_defaults(module: ast.Module) -> dict[str, dict[str, ast.expr]]:
    defaults: dict[str, dict[str, ast.expr]] = {}
    for node in module.body:
        if not isinstance(node, ast.ClassDef):
            continue
        attrs: dict[str, ast.expr] = {}
        for stmt in node.body:
            value = _assignment_value(stmt)
            if value is None:
                continue
            targets = list(stmt.targets) if isinstance(stmt, ast.Assign) else [stmt.target] if isinstance(stmt, ast.AnnAssign) else []
            for target in targets:
                if isinstance(target, ast.Name):
                    attrs.setdefault(target.id, value)
        if attrs:
            defaults[node.name.lower()] = attrs
    return defaults


def _collect_static_assignments(module: ast.Module) -> dict[str, ast.expr]:
    assignments: dict[str, ast.expr] = {}
    class_defaults = _collect_class_attribute_defaults(module)
    for node in ast.walk(module):
        value = _assignment_value(node)
        if value is None:
            continue
        targets = list(node.targets) if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
        for target in targets:
            if (
                isinstance(target, (ast.Tuple, ast.List))
                and isinstance(value, (ast.Tuple, ast.List))
                and len(target.elts) == len(value.elts)
            ):
                for item, item_value in zip(target.elts, value.elts, strict=True):
                    if isinstance(item, ast.Name):
                        assignments.setdefault(item.id, item_value)
            key = _assignment_target_key(target)
            if key:
                assignments.setdefault(key, value)
            if not isinstance(target, ast.Name):
                continue
            if isinstance(value, ast.Call):
                call_name = _call_name(value).rsplit(".", 1)[-1]
                for attr, attr_value in class_defaults.get(call_name, {}).items():
                    assignments.setdefault(f"{target.id}.{attr}", attr_value)
                for keyword in value.keywords:
                    if keyword.arg:
                        assignments[f"{target.id}.{keyword.arg}"] = keyword.value
                if call_name == "simplenamespace":
                    for keyword in value.keywords:
                        if keyword.arg:
                            assignments[f"{target.id}.{keyword.arg}"] = keyword.value
    return assignments


def _detect_tuple_bound_int(code: str, names: tuple[str, ...]) -> int | None:
    """Resolve literal tuple settings without treating a neighbor's value as this name's."""
    try:
        module = ast.parse(code or "")
    except SyntaxError:
        return None
    assignments = _collect_static_assignments(module)
    for node in ast.walk(module):
        if not isinstance(node, ast.Assign) or not isinstance(node.value, (ast.Tuple, ast.List)):
            continue
        for target in node.targets:
            if not isinstance(target, (ast.Tuple, ast.List)) or len(target.elts) != len(node.value.elts):
                continue
            for item in target.elts:
                if isinstance(item, ast.Name) and item.id in names:
                    value = _resolve_static_int(assignments.get(item.id), assignments)
                    if value is not None:
                        return value
    return None


def _resolve_static_int(expr: ast.expr | None, assignments: dict[str, ast.expr], seen: set[str] | None = None) -> int | None:
    if expr is None:
        return None
    if isinstance(expr, ast.Constant) and isinstance(expr.value, int) and not isinstance(expr.value, bool):
        return int(expr.value)
    if isinstance(expr, ast.Name):
        seen = set(seen or ())
        if expr.id in seen:
            return None
        seen.add(expr.id)
        return _resolve_static_int(assignments.get(expr.id), assignments, seen)
    if isinstance(expr, ast.Attribute):
        key = _safe_unparse(expr)
        if key:
            seen = set(seen or ())
            if key in seen:
                return None
            seen.add(key)
            value = _resolve_static_int(assignments.get(key), assignments, seen)
            if value is not None:
                return value
    if isinstance(expr, ast.Subscript):
        key = _safe_unparse(expr)
        if key:
            seen = set(seen or ())
            if key in seen:
                return None
            seen.add(key)
            value = _resolve_static_int(assignments.get(key), assignments, seen)
            if value is not None:
                return value
        container = expr.value
        container_expr = assignments.get(container.id) if isinstance(container, ast.Name) else None
        lookup_key = _literal_key(expr.slice)
        if isinstance(container_expr, ast.Dict) and lookup_key is not None:
            for key_node, value_node in zip(container_expr.keys, container_expr.values, strict=False):
                if _literal_key(key_node) == lookup_key:
                    return _resolve_static_int(value_node, assignments, seen)
        if isinstance(container_expr, (ast.List, ast.Tuple)) and isinstance(lookup_key, int):
            if 0 <= lookup_key < len(container_expr.elts):
                return _resolve_static_int(container_expr.elts[lookup_key], assignments, seen)
    if (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Name)
        and expr.func.id == "int"
        and len(expr.args) == 1
        and not expr.keywords
    ):
        return _resolve_static_int(expr.args[0], assignments, seen)
    if (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Name)
        and expr.func.id in {"min", "max"}
        and expr.args
        and not expr.keywords
    ):
        values = [_resolve_static_int(argument, assignments, seen) for argument in expr.args]
        if any(value is None for value in values):
            return None
        resolved = [int(value) for value in values if value is not None]
        return min(resolved) if expr.func.id == "min" else max(resolved)
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, (ast.UAdd, ast.USub)):
        value = _resolve_static_int(expr.operand, assignments, seen)
        if value is not None:
            return value if isinstance(expr.op, ast.UAdd) else -value
    if isinstance(expr, ast.BinOp):
        left = _resolve_static_int(expr.left, assignments, seen)
        right = _resolve_static_int(expr.right, assignments, seen)
        if left is None or right is None:
            return None
        if isinstance(expr.op, ast.Mult):
            return left * right
        if isinstance(expr.op, ast.FloorDiv) and right:
            return left // right
        if isinstance(expr.op, ast.Add):
            return left + right
        if isinstance(expr.op, ast.Sub):
            return left - right
    if isinstance(expr, ast.IfExp):
        left = _resolve_static_int(expr.body, assignments, seen)
        right = _resolve_static_int(expr.orelse, assignments, seen)
        return left if left == right else (left if right is None else right if left is None else None)
    return None


def _call_name(call: ast.Call) -> str:
    try:
        return ast.unparse(call.func).lower()
    except Exception:
        return ""


def _expr_names(expr: ast.AST | None) -> set[str]:
    return {node.id for node in ast.walk(expr) if isinstance(node, ast.Name)} if expr is not None else set()


def _loader_role(call: ast.Call, parent_target: str | None) -> str | None:
    call_name = _call_name(call)
    if "loader" not in call_name and "dataloader" not in call_name:
        return None
    evidence = " ".join(
        [
            str(parent_target or ""),
            call_name,
            *(ast.unparse(arg) for arg in call.args[:1]),
        ]
    ).lower()
    if any(token in evidence for token in _NON_TRAIN_ROLE_TOKENS):
        return "non_train"
    if any(token in evidence for token in _TRAIN_ROLE_TOKENS):
        return "train"
    for keyword in call.keywords:
        if keyword.arg == "shuffle" and isinstance(keyword.value, ast.Constant):
            return "train" if keyword.value.value is True else None
    return None


def analyze_training_batch_contract(code: str) -> TrainingBatchContract:
    """Find a role-scoped, statically controllable training batch-size knob."""
    try:
        module = ast.parse(code or "")
    except SyntaxError as exc:
        return TrainingBatchContract(unsupported_reason=f"syntax error: {exc.msg}")

    assignments = _collect_static_assignments(module)
    parent_targets: dict[int, str] = {}
    enclosing_functions: dict[int, ast.FunctionDef | ast.AsyncFunctionDef] = {}
    loader_factory_batch_parameters: dict[str, tuple[str, int]] = {}

    class _FunctionContextVisitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.stack: list[ast.FunctionDef | ast.AsyncFunctionDef] = []

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            self.stack.append(node)
            self.generic_visit(node)
            self.stack.pop()

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            self.stack.append(node)
            self.generic_visit(node)
            self.stack.pop()

        def visit_Call(self, node: ast.Call) -> None:
            if self.stack:
                enclosing_functions[id(node)] = self.stack[-1]
            self.generic_visit(node)

    _FunctionContextVisitor().visit(module)
    for function in (
        node for node in ast.walk(module) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ):
        parameters = [*function.args.posonlyargs, *function.args.args]
        parameter_indexes = {parameter.arg: index for index, parameter in enumerate(parameters)}
        factory_parameters: set[str] = set()
        for inner_call in (node for node in ast.walk(function) if isinstance(node, ast.Call)):
            if "dataloader" not in _call_name(inner_call):
                continue
            batch_expr = next(
                (keyword.value for keyword in inner_call.keywords if keyword.arg == "batch_size"),
                inner_call.args[1] if len(inner_call.args) >= 2 else None,
            )
            if isinstance(batch_expr, ast.Name) and batch_expr.id in parameter_indexes:
                factory_parameters.add(batch_expr.id)
        if len(factory_parameters) == 1:
            parameter_name = next(iter(factory_parameters))
            loader_factory_batch_parameters[function.name.lower()] = (
                parameter_name,
                parameter_indexes[parameter_name],
            )
    for node in ast.walk(module):
        name = _assignment_name(node)
        value = _assignment_value(node)
        if name and value is not None:
            if isinstance(value, ast.Call):
                parent_targets[id(value)] = name

    sites: list[TrainingBatchSite] = []
    symbols: set[str] = set()
    diagnostics: list[str] = []
    site_values: list[int] = []
    for call in (node for node in ast.walk(module) if isinstance(node, ast.Call)):
        role = _loader_role(call, parent_targets.get(id(call)))
        if role != "train":
            continue
        candidates: list[tuple[str, ast.expr]] = []
        for keyword in call.keywords:
            if keyword.arg in {"batch_size", "train_batch_size", "per_device_train_batch_size"}:
                candidates.append((f"keyword:{keyword.arg}", keyword.value))
        if not candidates:
            call_leaf = _call_name(call).rsplit(".", 1)[-1]
            factory_parameter = loader_factory_batch_parameters.get(call_leaf)
            if factory_parameter is not None:
                parameter_name, parameter_index = factory_parameter
                if len(call.args) > parameter_index:
                    candidates.append((f"positional:{parameter_index}", call.args[parameter_index]))
                else:
                    keyword_expr = next(
                        (keyword.value for keyword in call.keywords if keyword.arg == parameter_name),
                        None,
                    )
                    if keyword_expr is not None:
                        candidates.append((f"keyword:{parameter_name}", keyword_expr))
            elif "dataloader" in _call_name(call) and len(call.args) >= 2:
                candidates.append(("positional:1", call.args[1]))
        for argument, expr in candidates:
            value = _resolve_static_int(expr, assignments)
            parameter_values: list[tuple[int, ast.expr]] = []
            enclosing = enclosing_functions.get(id(call))
            if value is None and enclosing is not None:
                parameters = [*enclosing.args.posonlyargs, *enclosing.args.args]
                parameter_names = [parameter.arg for parameter in parameters]
                referenced_parameters = sorted(_expr_names(expr) & set(parameter_names))
                if len(referenced_parameters) == 1:
                    parameter_name = referenced_parameters[0]
                    parameter_index = parameter_names.index(parameter_name)
                    for caller in (node for node in ast.walk(module) if isinstance(node, ast.Call)):
                        caller_name = _call_name(caller).rsplit(".", 1)[-1]
                        if caller_name != enclosing.name.lower():
                            continue
                        caller_expr = caller.args[parameter_index] if len(caller.args) > parameter_index else None
                        if caller_expr is None:
                            caller_expr = next(
                                (keyword.value for keyword in caller.keywords if keyword.arg == parameter_name),
                                None,
                            )
                        parameter_assignments = dict(assignments)
                        if caller_expr is not None:
                            parameter_assignments[parameter_name] = caller_expr
                        caller_value = _resolve_static_int(expr, parameter_assignments)
                        if caller_value is not None and caller_expr is not None:
                            parameter_values.append((caller_value, caller_expr))
                    if not parameter_values:
                        default_offset = len(parameters) - len(enclosing.args.defaults)
                        if parameter_index >= default_offset:
                            default_expr = enclosing.args.defaults[
                                parameter_index - default_offset
                            ]
                            default_value = _resolve_static_int(default_expr, assignments)
                            if default_value is not None:
                                parameter_values.append((default_value, default_expr))
                    if parameter_values:
                        value = max(item[0] for item in parameter_values)
                        symbols.add(parameter_name)
                        for _, caller_expr in parameter_values:
                            symbols.update(name for name in _expr_names(caller_expr) if _name_looks_like_train_batch(name))
                        if len({item[0] for item in parameter_values}) > 1:
                            diagnostics.append(
                                f"line {getattr(call, 'lineno', 0)} uses static fallback batch values; probing starts from {value}"
                            )
            if value is None:
                diagnostics.append(f"line {getattr(call, 'lineno', 0)} training batch expression is not statically resolvable")
                continue
            site_values.append(value)
            symbols.update(name for name in _expr_names(expr) if _name_looks_like_train_batch(name))
            sites.append(
                TrainingBatchSite(
                    lineno=int(getattr(call, "lineno", 0)),
                    col_offset=int(getattr(call, "col_offset", 0)),
                    argument=argument,
                    expression=ast.unparse(expr),
                )
            )

    if not sites:
        reason = "no statically proven training DataLoader batch argument"
        if diagnostics:
            reason = diagnostics[0]
        return TrainingBatchContract(unsupported_reason=reason, diagnostics=tuple(diagnostics))

    unique_values = set(site_values)
    if len(unique_values) != 1:
        return TrainingBatchContract(
            batch_symbols=tuple(sorted(symbols)),
            train_sites=tuple(sites),
            unsupported_reason="training loader sites resolve to different initial batch sizes",
            diagnostics=tuple(diagnostics),
        )

    minimum = 1
    for node in ast.walk(module):
        if not isinstance(node, ast.Compare) or len(node.ops) != 1 or len(node.comparators) != 1:
            continue
        left_names = _expr_names(node.left)
        right_value = _resolve_static_int(node.comparators[0], assignments)
        if left_names & symbols and right_value is not None and isinstance(node.ops[0], (ast.GtE, ast.Gt)):
            minimum = max(minimum, right_value + (1 if isinstance(node.ops[0], ast.Gt) else 0))

    return TrainingBatchContract(
        initial_batch_size=site_values[0],
        minimum_batch_size=minimum,
        batch_symbols=tuple(sorted(symbols)),
        train_sites=tuple(sites),
        confidence="high",
        diagnostics=tuple(diagnostics),
    )


def supports_cooperative_trial(code: str) -> bool:
    """Recognize the explicit script-side safe-step/checkpoint integration."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
    attributes = [call.func.attr for call in calls if isinstance(call.func, ast.Attribute)]
    state_writers = {
        ast.dump(call.func.value)
        for call in calls
        if isinstance(call.func, ast.Attribute) and call.func.attr == "state_dict"
    }
    state_loaders = {
        ast.dump(call.func.value)
        for call in calls
        if isinstance(call.func, ast.Attribute) and call.func.attr == "load_state_dict"
    }
    safe_points = [
        call
        for call in calls
        if isinstance(call.func, ast.Attribute) and call.func.attr == "safe_point"
    ]
    checkpoint_keys = {
        key.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Dict)
        for key in node.keys
        if isinstance(key, ast.Constant) and isinstance(key.value, str)
    }
    return (
        any(
            isinstance(call.func, ast.Name)
            and call.func.id == "script_scheduler_context"
            for call in calls
        )
        and any(
            isinstance(call.func, ast.Attribute)
            and call.func.attr == "load_resume_checkpoint"
            for call in calls
        )
        and any(
            isinstance(call.func, ast.Attribute)
            and call.func.attr == "safe_point"
            and any(keyword.arg == "state_factory" for keyword in call.keywords)
            and any(keyword.arg == "steps_per_epoch" for keyword in call.keywords)
            and any(keyword.arg == "global_step" for keyword in call.keywords)
            and any(keyword.arg == "epoch" for keyword in call.keywords)
            and any(
                isinstance(arg, ast.Attribute) and arg.attr == "STEP"
                for arg in call.args
            )
            for call in calls
        )
        and all(
            any(
                any(
                    isinstance(arg, ast.Attribute) and arg.attr == point
                    for arg in call.args
                )
                for call in safe_points
            )
            for point in ("BEFORE_TRAIN", "EPOCH")
        )
        and len(state_writers) >= 2
        and state_writers <= state_loaders
        and "get_rng_state" in attributes
        and "set_rng_state" in attributes
        and "global_step" in checkpoint_keys
        and bool(checkpoint_keys & {"step_in_epoch", "sampler_state", "data_state"})
        and any(
            isinstance(node, ast.Attribute) and node.attr == "max_epochs"
            for node in ast.walk(tree)
        )
    )


def normalized_mlevolve_script_signature(code: str) -> str:
    """Return a stable signature for generated code while ignoring batch-size edits."""
    normalized = code or ""
    for pattern in _BATCH_PROBE_NORMALIZE_PATTERNS:
        normalized = re.sub(pattern, r"\1<BS>", normalized)
    return sha1(normalized.encode("utf-8")).hexdigest()


def code_supports_batch_probe(code: str) -> bool:
    return analyze_training_batch_contract(code).supported


def detect_initial_batch_size(code: str) -> int | None:
    contract = analyze_training_batch_contract(code)
    if contract.initial_batch_size is not None:
        return contract.initial_batch_size
    tuple_value = _detect_tuple_bound_int(code, BATCH_PARAM_NAMES)
    if tuple_value is not None:
        return tuple_value
    match = _BATCH_PARAM_PATTERN.search(code or "")
    return _safe_int(match.group(1)) if match else None


def detect_epoch_count(code: str) -> int | None:
    tuple_value = _detect_tuple_bound_int(code, EPOCH_PARAM_NAMES)
    if tuple_value is not None:
        return tuple_value
    match = _EPOCH_PARAM_PATTERN.search(code or "")
    if match:
        return _safe_int(match.group(1))
    literal = _EPOCH_DICT_LITERAL_PATTERN.search(code or "")
    if literal:
        return _safe_int(literal.group(1))
    argparse_default = _ARGPARSE_EPOCH_DEFAULT_PATTERN.search(code or "")
    if argparse_default:
        return _safe_int(argparse_default.group(1))

    # Multi-stage candidates often use `NUM_EPOCHS_STAGE1` and
    # `NUM_EPOCHS_STAGE2` rather than a single generic epoch setting.  A
    # scheduler must account for both sequential loops; otherwise it has no
    # total-runtime estimate and falls back to an unprofiled solo dispatch.
    try:
        tree = ast.parse(code or "")
    except SyntaxError:
        return None
    stage_values: dict[str, int] = {}
    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        targets: list[ast.expr] = []
        value: ast.expr | None = None
        if isinstance(node, ast.Assign):
            targets, value = list(node.targets), node.value
        elif isinstance(node, ast.AnnAssign):
            targets, value = [node.target], node.value
        for target in targets:
            if not isinstance(target, ast.Name):
                continue
            if isinstance(value, ast.Constant) and isinstance(value.value, int):
                if _STAGED_EPOCH_NAME_PATTERN.fullmatch(target.id):
                    stage_values[target.id] = int(value.value)
            elif isinstance(value, ast.Name):
                # Generated two-stage programs frequently use a readable
                # local alias such as `total_epochs = NUM_EPOCHS_STAGE2`
                # before the second `range(total_epochs)` loop.
                aliases[target.id] = value.id

    executed_stages: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.For) or not isinstance(node.iter, ast.Call):
            continue
        if not isinstance(node.iter.func, ast.Name) or node.iter.func.id != "range":
            continue
        if len(node.iter.args) != 1:
            continue
        # A generated staged loop can be direct (``range(STAGE1_EPOCHS)``)
        # or probe-safe (``range(min(PROBE_MAX, STAGE1_EPOCHS) if ... else
        # STAGE1_EPOCHS)``).  Count only names used in an actual range bound,
        # then resolve simple aliases before matching known stage constants.
        for name_node in ast.walk(node.iter.args[0]):
            if not isinstance(name_node, ast.Name):
                continue
            name = name_node.id
            seen: set[str] = set()
            while name in aliases and name not in seen:
                seen.add(name)
                name = aliases[name]
            if name in stage_values:
                executed_stages.add(name)
    if executed_stages:
        return sum(stage_values[name] for name in executed_stages)
    return None


def detect_input_resolution(code: str) -> int | str | None:
    code = code or ""
    tuple_match = _RESOLUTION_TUPLE_PATTERN.search(code)
    if tuple_match:
        height = _safe_int(tuple_match.group(1))
        width = _safe_int(tuple_match.group(2))
        if height is not None and width is not None:
            return height if height == width else f"{height}x{width}"
    geometry_matches = list(_TORCHVISION_GEOMETRY_PATTERN.finditer(code))
    if geometry_matches:
        geometry_match = geometry_matches[-1]
        height = _safe_int(geometry_match.group(1) or geometry_match.group(3))
        width = _safe_int(geometry_match.group(2) or geometry_match.group(3))
        if height is not None and width is not None:
            return height if height == width else f"{height}x{width}"
    single_match = _RESOLUTION_SINGLE_PATTERN.search(code)
    if not single_match:
        return None
    return _safe_int(single_match.group(1))


def detect_fold_count(code: str) -> int | None:
    match = _FOLD_PARAM_PATTERN.search(code or "")
    if match:
        return _safe_int(match.group(1))
    try:
        tree = ast.parse(code or "")
    except SyntaxError:
        return None
    constants = {
        target.id: node.value.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Constant)
        and type(node.value.value) is int
        for target in node.targets
        if isinstance(target, ast.Name)
    }
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        constructor = node.func.id if isinstance(node.func, ast.Name) else (
            node.func.attr if isinstance(node.func, ast.Attribute) else ""
        )
        if constructor not in {"KFold", "StratifiedKFold"}:
            continue
        split_arg = next((kw.value for kw in node.keywords if kw.arg == "n_splits"), None)
        if isinstance(split_arg, ast.Constant) and type(split_arg.value) is int:
            count = split_arg.value
        elif isinstance(split_arg, ast.Name):
            count = constants.get(split_arg.id)
        else:
            count = None
        if count is not None and count > 1:
            return count
    return None


def detect_training_repeat_count(code: str) -> int | None:
    """Count static top-level calls to training functions across literal loops.

    This excludes fold loops because ``detect_fold_count`` accounts for them
    separately. The result is a planned upper bound, not a runtime guarantee:
    generated scripts may break early or skip failed models.
    """
    try:
        tree = ast.parse(code or "")
    except SyntaxError:
        return None

    def is_backward(node: ast.AST) -> bool:
        return (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "backward"
        )

    # A shared epoch function may train or evaluate depending on a literal
    # boolean argument. Only exclude calls known to take the evaluation path.
    training_functions: dict[str, tuple[str, int] | None] = {}
    for statement in tree.body:
        if not isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        backward_calls = {id(node) for node in ast.walk(statement) if is_backward(node)}
        if not backward_calls:
            continue
        parameters = statement.args.posonlyargs + statement.args.args
        guarded_parameter = None
        for index, parameter in enumerate(parameters):
            guarded_calls = {
                id(node)
                for branch in ast.walk(statement)
                if isinstance(branch, ast.If)
                and isinstance(branch.test, ast.Name)
                and branch.test.id == parameter.arg
                for child in branch.body
                for node in ast.walk(child)
                if is_backward(node)
            }
            if backward_calls <= guarded_calls:
                guarded_parameter = (parameter.arg, index)
                break
        training_functions[statement.name] = guarded_parameter
    if not training_functions:
        return None

    def is_training_call(node: ast.AST) -> bool:
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            return False
        if node.func.id not in training_functions:
            return False
        guard = training_functions[node.func.id]
        if guard is None:
            return True
        name, index = guard
        argument = next((keyword.value for keyword in node.keywords if keyword.arg == name), None)
        if argument is None and index < len(node.args):
            argument = node.args[index]
        return not (
            isinstance(argument, ast.Constant)
            and argument.value is False
        )

    literal_lengths: dict[str, int] = {}
    for statement in tree.body:
        if not isinstance(statement, (ast.Assign, ast.AnnAssign)):
            continue
        value = statement.value
        if not isinstance(value, (ast.List, ast.Tuple)):
            continue
        try:
            ast.literal_eval(value)
        except (ValueError, TypeError, SyntaxError, MemoryError):
            continue
        targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
        for target in targets:
            if isinstance(target, ast.Name):
                literal_lengths[target.id] = len(value.elts)

    def iterations(loop: ast.For) -> int | None:
        if any("fold" in node.id.lower() for node in ast.walk(loop.target) if isinstance(node, ast.Name)):
            return 1
        source = loop.iter
        if isinstance(source, ast.Call) and isinstance(source.func, ast.Name) and source.func.id == "enumerate" and source.args:
            source = source.args[0]
        if isinstance(source, ast.Name):
            return literal_lengths.get(source.id)
        if isinstance(source, (ast.List, ast.Tuple)):
            return len(source.elts)
        return None

    def count_statements(statements: list[ast.stmt]) -> int:
        count = 0
        for statement in statements:
            if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(statement, (ast.For, ast.AsyncFor)):
                nested = count_statements(statement.body)
                if isinstance(statement, ast.For) and nested:
                    count += nested * (iterations(statement) or 1)
                continue
            if isinstance(statement, (ast.If, ast.Try, ast.While, ast.With)):
                count += count_statements(statement.body)
                continue
            count += sum(is_training_call(node) for node in ast.walk(statement))
        return count

    return count_statements(tree.body) or None


def detect_ensemble_count(code: str) -> int | None:
    match = _ENSEMBLE_PARAM_PATTERN.search(code or "")
    if not match:
        return None
    return _safe_int(match.group(1))


def detect_tta_count(code: str) -> int | None:
    match = _TTA_PARAM_PATTERN.search(code or "")
    if match:
        return _safe_int(match.group(1))
    if _TTA_BOOL_PATTERN.search(code or ""):
        return 1
    return None


def detect_model_key(code: str) -> str | None:
    match = _MODEL_PARAM_PATTERN.search(code or "")
    if match:
        return _clean_model_key(match.group(1))

    timm_match = re.search(r"timm\.create_model\(\s*['\"]([^'\"]+)['\"]", code or "")
    if timm_match:
        return _clean_model_key(timm_match.group(1))

    hf_match = re.search(r"\.from_pretrained\(\s*['\"]([^'\"]+)['\"]", code or "")
    if hf_match:
        return _clean_model_key(hf_match.group(1))

    torch_hub_match = re.search(r"torch\.hub\.load\([^,]+,\s*['\"]([^'\"]+)['\"]", code or "")
    if torch_hub_match:
        return _clean_model_key(torch_hub_match.group(1))

    return None


def detect_model_family(code: str) -> str | None:
    match = _MODEL_FAMILY_PARAM_PATTERN.search(code or "")
    if not match:
        return None
    return _clean_model_key(match.group(1))


def detect_model_branch(code: str) -> str | None:
    match = _MODEL_BRANCH_PARAM_PATTERN.search(code or "")
    if not match:
        return None
    return _canonical_branch_name(match.group(1))


def detect_framework(code: str) -> str:
    code_lower = (code or "").lower()
    if "import torch" in code_lower or "from torch" in code_lower or "torch." in code_lower:
        return "pytorch"
    if "tensorflow" in code_lower or "keras" in code_lower:
        return "tensorflow"
    if "xgboost" in code_lower:
        return "xgboost"
    if "lightgbm" in code_lower:
        return "lightgbm"
    if "sklearn" in code_lower or "scikit" in code_lower:
        return "sklearn"
    return "pytorch"


def _top_level_bool_assignment(code: str, names: tuple[str, ...]) -> bool | None:
    """Resolve explicit module-level feature flags without inspecting dormant branches."""
    try:
        module = ast.parse(code or "")
    except SyntaxError:
        return None
    expected = {name.lower() for name in names}
    resolved: bool | None = None
    for statement in module.body:
        name = _assignment_name(statement)
        value = _assignment_value(statement)
        if name is None or name.lower() not in expected:
            continue
        if isinstance(value, ast.Constant) and isinstance(value.value, bool):
            resolved = value.value
    return resolved


def detect_uses_amp(code: str) -> bool:
    configured = _top_level_bool_assignment(
        code,
        ("USE_AMP", "AMP_ENABLED", "ENABLE_AMP", "use_amp", "amp_enabled"),
    )
    if configured is not None:
        return configured
    code_lower = (code or "").lower()
    return any(
        token in code_lower
        for token in (
            "autocast",
            "gradscaler",
            "torch.amp",
            "cuda.amp",
            "bfloat16",
            "float16",
            "transformer_engine",
            "te.autocast",
        )
    )


def detect_precision_mode(code: str) -> str | None:
    code_text = code or ""
    code_lower = code_text.lower()
    if _uses_nvfp4_training_recipe(code_text):
        return "nvfp4_te"
    if "mxfp8blockscaling" in code_lower and _uses_transformer_engine(code_text):
        return "mxfp8_te"
    if _uses_transformer_engine(code_text) and "e5m2" in code_lower and "hybrid" not in code_lower:
        return "fp8_e5m2_pure"
    if _uses_transformer_engine(code_text) and (
        "fp8" in code_lower
        or "delayedscaling" in code_lower
        or "float8" in code_lower
        or "format.hybrid" in code_lower
    ):
        return "fp8_te"
    amp_enabled = _top_level_bool_assignment(
        code_text,
        ("USE_AMP", "AMP_ENABLED", "ENABLE_AMP", "use_amp", "amp_enabled"),
    )
    if amp_enabled is False:
        tf32_enabled = _top_level_bool_assignment(
            code_text,
            ("USE_TF32", "TF32_ENABLED", "ENABLE_TF32", "use_tf32", "tf32_enabled"),
        )
        return "tf32" if tf32_enabled else "fp32"
    for pattern in (_PRECISION_STRING_PATTERN, _PRECISION_TORCH_DTYPE_PATTERN, _AUTOCAST_DTYPE_PATTERN):
        match = pattern.search(code_text)
        if match:
            precision = _normalize_precision_mode(match.group(1))
            if precision:
                if precision == "nvfp4_te" and not _uses_nvfp4_training_recipe(code_text):
                    return "generic_fp4"
                return precision
    if "prepare_qat" in code_lower or "quantizationawaretraining" in code_lower:
        return "int8_training"
    if "torch.bfloat16" in code_lower or "bfloat16" in code_lower or "bf16" in code_lower:
        return "bf16"
    if "torch.float16" in code_lower or "float16" in code_lower or "fp16" in code_lower:
        return "fp16"
    if "allow_tf32" in code_lower or "set_float32_matmul_precision" in code_lower or "tf32" in code_lower:
        return "tf32"
    if "torch.float32" in code_lower or "float32" in code_lower or "fp32" in code_lower:
        return "fp32"
    if "autocast" in code_lower:
        return "mixed"
    return None


def detect_precision_backend(code: str) -> str | None:
    if _uses_transformer_engine(code):
        return "transformer_engine"
    return None


def detect_precision_model_adaptation(code: str) -> str | None:
    code_lower = (code or "").lower()
    if not _uses_transformer_engine(code):
        return None
    adaptation_tokens = (
        "te.linear",
        "te.layernormlinear",
        "te.transformerlayer",
        "transformer_engine.pytorch.linear",
        "transformer_engine.pytorch.layernormlinear",
        "transformer_engine.pytorch.transformerlayer",
        "replace_layers",
        "replace_linear",
        "convert_to_transformer_engine",
        "te_module",
    )
    if any(token in code_lower for token in adaptation_tokens):
        return "te_module_replacement"
    return None


def detect_learning_rate(code: str) -> float | None:
    match = _LEARNING_RATE_PARAM_PATTERN.search(code or "")
    if not match:
        return None
    return _safe_float(match.group(1))


def detect_weight_decay(code: str) -> float | None:
    match = _WEIGHT_DECAY_PARAM_PATTERN.search(code or "")
    if not match:
        return None
    return _safe_float(match.group(1))


def detect_gradient_accumulation_steps(code: str) -> int | None:
    match = _GRADIENT_ACCUMULATION_PARAM_PATTERN.search(code or "")
    if not match:
        return None
    return _safe_int(match.group(1))


def detect_warmup_steps(code: str) -> int | None:
    match = _WARMUP_STEPS_PARAM_PATTERN.search(code or "")
    if not match:
        return None
    return _safe_int(match.group(1))


def detect_scheduler_total_steps(code: str) -> int | None:
    match = _SCHEDULER_TOTAL_STEPS_PARAM_PATTERN.search(code or "")
    if not match:
        return None
    return _safe_int(match.group(1))


def detect_quality_safe_physical_batch_sizes(code: str) -> list[int] | None:
    """Read the agent-approved physical-batch envelope when it is explicit."""
    match = _QUALITY_SAFE_BATCH_PARAM_PATTERN.search(code or "")
    if not match:
        return None
    values = []
    for token in match.group(1).split(","):
        parsed = _safe_int(token.strip())
        if parsed is not None and parsed > 0:
            values.append(parsed)
    return sorted(set(values)) or None


def detect_learning_rate_scaling_policy(code: str) -> str | None:
    match = _LEARNING_RATE_SCALING_POLICY_PATTERN.search(code or "")
    return match.group(1).lower() if match else None


def detect_validation_early_stopping(code: str) -> bool:
    """Conservatively recognize validation-driven early stopping in raw scripts."""
    lowered = (code or "").lower()
    if "earlystopping(" in lowered or "early_stopping_patience" in lowered:
        return "val" in lowered or "validation" in lowered or "eval" in lowered
    has_patience_state = any(
        token in lowered
        for token in ("patience", "epochs_without_improvement", "no_improve", "bad_epochs")
    )
    return has_patience_state and "break" in lowered and (
        "val" in lowered or "validation" in lowered or "eval" in lowered
    )


def detect_num_workers(code: str) -> int | None:
    match = _NUM_WORKERS_PARAM_PATTERN.search(code or "")
    if not match:
        return None
    return _safe_int(match.group(1))


def detect_random_seed(code: str) -> int | None:
    match = _RANDOM_SEED_PARAM_PATTERN.search(code or "")
    if not match:
        return None
    return _safe_int(match.group(1))


def detect_requires_gpu(code: str) -> bool:
    code_lower = (code or "").lower()
    if not code_lower:
        return True
    if any(token in code_lower for token in ("cuda", "torch.cuda", ".to(device)", ".cuda(")):
        return True
    if detect_framework(code) == "pytorch":
        return True
    return False


def detect_cuda_training_execution(code: str) -> bool:
    """Return whether source contains an actual CUDA PyTorch training loop.

    Merely extracting frozen features on CUDA and fitting a CPU estimator is not
    an accelerator-training workload.  Controlled scheduler measurements use
    this narrow source contract to keep such candidates out of the run.
    """
    lowered = (code or "").lower()
    if not lowered:
        return False
    uses_torch = "import torch" in lowered or "from torch" in lowered
    uses_cuda_device = "torch.device" in lowered and "cuda" in lowered
    # Accept both ``model.to(device)`` and chained construction such as
    # ``model = build_model(...).to(device)``.
    moves_model = bool(
        re.search(r"\.to\(\s*(?:device|device_name|dev)\b", lowered)
    )
    backward = ".backward(" in lowered
    optimizer_step = "optimizer.step(" in lowered or "scaler.step(" in lowered
    optimizer = "torch.optim" in lowered or "from torch.optim" in lowered
    return all((uses_torch, uses_cuda_device, moves_model, optimizer, backward, optimizer_step))


def _canonical_branch_name(value: str | None) -> str | None:
    cleaned = _clean_model_key(value)
    if not cleaned:
        return None
    normalized = cleaned.lower().replace(":", "-").replace("/", "-")
    normalized = re.sub(r"[_-]+", "-", normalized)
    compact = normalized.replace("-", "_")
    resnet = re.search(r"(?:^|_)resnet_?(\d+)(?:d|v\d+|_[a-z0-9]+)?(?:_|$)", compact)
    if resnet:
        return f"resnet{resnet.group(1)}"
    efficientnet = re.search(r"(?:^|_)efficientnet[_-]?([a-z]\d+)", compact)
    if efficientnet:
        return f"efficientnet-{efficientnet.group(1)}"
    convnext = re.search(r"(?:^|_)convnext[_-]?([a-z]+)", compact)
    if convnext:
        return f"convnext-{convnext.group(1)}"
    swin = re.search(r"(?:^|_)swin[_-]?([a-z0-9]+)", compact)
    if swin:
        return f"swin-{swin.group(1)}"
    vit = re.search(r"(?:^|_)(?:vit|vision-transformer)[_-]?([a-z0-9]+)?", compact)
    if vit:
        suffix = vit.group(1)
        return f"vit-{suffix}" if suffix else "vit"
    return normalized or None


def infer_branch_name(model_key: str | None, code: str = "") -> str | None:
    text = f"{model_key or ''} {code or ''}"
    branch = _canonical_branch_name(model_key)
    if branch:
        return branch
    for pattern in (
        r"timm\.create_model\(\s*['\"]([^'\"]+)['\"]",
        r"\.from_pretrained\(\s*['\"]([^'\"]+)['\"]",
        r"torch\.hub\.load\([^,]+,\s*['\"]([^'\"]+)['\"]",
        r"\b(resnet\d+[a-z]?(?:[_-]v\d+|[_-][a-z0-9]+)?)\b",
        r"\b(efficientnet[_-]?[a-z]\d+)\b",
        r"\b(convnext[_-]?[a-z]+)\b",
        r"\b(swin[_-]?[a-z0-9]+)\b",
        r"\b(vit[_-]?[a-z0-9]+)\b",
    ):
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            branch = _canonical_branch_name(match.group(1))
            if branch:
                return branch
    return None


def infer_model_family(model_key: str | None, code: str = "") -> str | None:
    branch = infer_branch_name(model_key, code)
    if branch:
        return branch
    text = f"{model_key or ''} {code or ''}".lower()
    if any(token in text for token in ("vit", "swin", "deit", "transformer", "bert", "roberta", "llama", "gpt")):
        return "transformer"
    if any(token in text for token in ("resnet", "efficientnet", "convnext", "cnn", "densenet", "mobilenet")):
        return "cnn"
    if any(token in text for token in ("unet", "segformer", "deeplab")):
        return "segmentation"
    if any(token in text for token in ("diffusion", "stable-diffusion", "vae")):
        return "diffusion"
    if any(token in text for token in ("xgboost", "lightgbm", "catboost", "randomforest")):
        return "gbdt"
    return None


def infer_architecture_family(model_key: str | None, code: str = "") -> str | None:
    """Infer the broad architecture family used to invalidate placement replay."""
    branch = infer_branch_name(model_key, code)
    branch_lower = str(branch or "").lower()
    if branch_lower.startswith(("vit", "swin", "deit")):
        return "transformer"
    if branch_lower.startswith(
        (
            "resnet",
            "efficientnet",
            "convnext",
            "densenet",
            "mobilenet",
            "unet",
            "deeplab",
            "cnn",
        )
    ):
        return "cnn"
    code_without_precision_backend = re.sub(
        r"transformer[_\. -]?engine",
        "",
        code or "",
        flags=re.IGNORECASE,
    )
    text = f"{branch or ''} {model_key or ''} {code_without_precision_backend}".lower()
    if any(
        token in text
        for token in ("vit", "swin", "deit", "transformer", "bert", "roberta", "llama", "gpt")
    ):
        return "transformer"
    if any(
        token in text
        for token in (
            "resnet",
            "efficientnet",
            "convnext",
            "cnn",
            "densenet",
            "mobilenet",
            "unet",
            "deeplab",
        )
    ):
        return "cnn"
    if any(token in text for token in ("diffusion", "stable-diffusion", "vae")):
        return "diffusion"
    if any(token in text for token in ("xgboost", "lightgbm", "catboost", "randomforest")):
        return "gbdt"
    return None


def introspect_training_script(code: str) -> dict[str, Any]:
    """Extract scheduler/MCP candidate hints from generated code."""
    code = code or ""
    explicit_branch_name = detect_model_branch(code)
    explicit_model_family = detect_model_family(code)
    model_key = detect_model_key(code)
    if (explicit_branch_name or explicit_model_family) and not model_key:
        model_key = explicit_branch_name or explicit_model_family
    inferred_branch_name = infer_branch_name(model_key, code)
    branch_name = explicit_branch_name or _canonical_branch_name(explicit_model_family) or inferred_branch_name
    branch_name_source = (
        "explicit_model_branch"
        if explicit_branch_name
        else ("model_family_alias" if explicit_model_family else ("inferred" if inferred_branch_name else None))
    )
    model_family = branch_name
    model_family_source = branch_name_source
    architecture_key = branch_name or _canonical_branch_name(model_key)
    architecture_family = infer_architecture_family(model_key or architecture_key, code)
    if not explicit_branch_name and not explicit_model_family and inferred_branch_name:
        logger.warning(
            "Generated script is missing MODEL_BRANCH; inferred branch_name=%s from model key/code.",
            inferred_branch_name,
        )
    batch_contract = analyze_training_batch_contract(code)
    candidate: dict[str, Any] = {
        "model_key": model_key,
        "branch_name": branch_name,
        "branch_name_source": branch_name_source,
        "model_family": model_family,
        "model_family_source": model_family_source,
        "architecture_key": architecture_key,
        "architecture_family": architecture_family,
        "proposed_batch_size": detect_initial_batch_size(code),
        "minimum_batch_size": batch_contract.minimum_batch_size if batch_contract.supported else None,
        "batch_probe_supported": batch_contract.supported,
        "batch_contract": batch_contract.to_dict(),
        "proposed_epochs": detect_epoch_count(code),
        "input_resolution": detect_input_resolution(code),
        "fold_count": detect_fold_count(code),
        "ensemble_count": detect_ensemble_count(code),
        "tta_count": detect_tta_count(code),
        "requires_gpu": detect_requires_gpu(code),
        "script_signature": normalized_mlevolve_script_signature(code) if code.strip() else None,
        "uses_amp": detect_uses_amp(code),
        "precision_mode": detect_precision_mode(code),
        "precision_backend": detect_precision_backend(code),
        "precision_model_adaptation": detect_precision_model_adaptation(code),
        "learning_rate": detect_learning_rate(code),
        "weight_decay": detect_weight_decay(code),
        "gradient_accumulation_steps": detect_gradient_accumulation_steps(code),
        "effective_batch_size": (
            (detect_initial_batch_size(code) or 0)
            * (detect_gradient_accumulation_steps(code) or 1)
        )
        or None,
        "warmup_steps": detect_warmup_steps(code),
        "scheduler_total_steps": detect_scheduler_total_steps(code),
        "quality_safe_physical_batch_sizes": detect_quality_safe_physical_batch_sizes(code),
        "learning_rate_scaling_policy": detect_learning_rate_scaling_policy(code),
        "has_validation_early_stopping": detect_validation_early_stopping(code),
        "num_workers": detect_num_workers(code),
        "random_seed": detect_random_seed(code),
        "framework": detect_framework(code),
    }
    return {key: value for key, value in candidate.items() if value is not None}


def _safe_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _safe_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _normalize_precision_mode(value: str) -> str | None:
    normalized = str(value or "").strip().lower().replace("torch.", "")
    normalized = normalized.replace("-", "_")
    if normalized in {"bf16", "bfloat16"}:
        return "bf16"
    if normalized in {"fp16", "float16", "half"}:
        return "fp16"
    if normalized in {"fp32", "float32"}:
        return "fp32"
    if normalized == "tf32":
        return "tf32"
    if normalized in {"fp8", "float8", "fp8_te", "te_fp8"}:
        return "fp8_te"
    if normalized in {"e5m2", "fp8_e5m2"}:
        return "fp8_e5m2_pure"
    if normalized in {"mxfp8", "mx_fp8", "mxfp8_te", "te_mxfp8"}:
        return "mxfp8_te"
    if normalized in {"nvfp4", "fp4", "nvfp4_te", "te_nvfp4"}:
        return "generic_fp4" if normalized == "fp4" else "nvfp4_te"
    if normalized in {"mxfp4", "mx_fp4"}:
        return "generic_fp4"
    if normalized in {"fp6", "float6", "mxfp6", "mx_fp6"}:
        return "fp6"
    if normalized in {"int8", "qint8", "uint8"}:
        return "int8_training"
    if normalized in {"amp", "mixed", "mixed_precision"}:
        return "mixed"
    return None


def _uses_transformer_engine(code: str) -> bool:
    code_lower = (code or "").lower()
    return any(
        token in code_lower
        for token in (
            "import transformer_engine",
            "from transformer_engine",
            "transformer_engine.",
            "te.autocast",
            "te.linear",
            "te.layernormlinear",
            "te.transformerlayer",
        )
    )


def _uses_nvfp4_training_recipe(code: str) -> bool:
    code_lower = (code or "").lower()
    return _uses_transformer_engine(code) and any(
        token in code_lower
        for token in (
            "nvfp4blockscaling",
            "recipe.nvfp4",
            "nvfp4_block_scaling",
        )
    )


def _clean_model_key(value: str) -> str | None:
    value = str(value or "").strip()
    if not value:
        return None
    return value
