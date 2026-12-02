"""Static, fail-closed recognition of a narrow custom U-Net proxy.

No generated source is imported or executed.  The returned architecture is a
trusted approximation for input-only Predictor advice, not an execution or
whole-script memory certificate.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass


@dataclass(frozen=True)
class TrustedUNetProxy:
    depth: int
    base_channels: int
    in_channels: int
    out_channels: int
    input_shape: tuple[int, int, int, int]

    @property
    def model_name(self) -> str:
        return (
            f"trusted_unet_d{self.depth}_b{self.base_channels}"
            f"_i{self.in_channels}_o{self.out_channels}"
        )

    def to_request(self) -> dict[str, int]:
        return {
            "depth": self.depth,
            "base_channels": self.base_channels,
            "in_channels": self.in_channels,
            "out_channels": self.out_channels,
        }


def _value(node: ast.AST, constants: dict[str, object]) -> object | None:
    if isinstance(node, ast.Name):
        return constants.get(node.id)
    if (
        isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        and node.func.id == "len" and len(node.args) == 1 and not node.keywords
    ):
        sequence = _value(node.args[0], constants)
        if isinstance(sequence, (list, tuple, set, frozenset)):
            return len(sequence)
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, MemoryError):
        return None


def _call_named(node: ast.AST, name: str) -> bool:
    return isinstance(node, ast.Call) and (
        isinstance(node.func, ast.Name) and node.func.id == name
        or isinstance(node.func, ast.Attribute) and node.func.attr == name
    )


def extract_trusted_unet_proxy(code: str) -> TrustedUNetProxy | None:
    """Recognize one static U-Net constructor and one literal training shape."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    constants: dict[str, object] = {}
    for statement in tree.body:
        if not isinstance(statement, ast.Assign):
            continue
        value = _value(statement.value, constants)
        for target in statement.targets:
            if isinstance(target, ast.Name) and value is not None:
                constants[target.id] = value

    classes = [
        statement for statement in tree.body
        if isinstance(statement, ast.ClassDef) and statement.name == "UNet"
        and any(
            isinstance(base, ast.Attribute) and base.attr == "Module"
            for base in statement.bases
        )
    ]
    if len(classes) != 1:
        return None
    methods = {
        statement.name: statement for statement in classes[0].body
        if isinstance(statement, ast.FunctionDef)
    }
    init, forward = methods.get("__init__"), methods.get("forward")
    if init is None or forward is None:
        return None
    depth = sum(_call_named(node, "ConvTranspose2d") for node in ast.walk(init))
    if depth not in {3, 4}:
        return None
    if not any(_call_named(node, "MaxPool2d") for node in ast.walk(init)):
        return None
    if sum(_call_named(node, "cat") for node in ast.walk(forward)) < depth:
        return None

    model_assignments = [
        statement for statement in tree.body
        if isinstance(statement, (ast.Assign, ast.AnnAssign))
    ]
    top_level_model_calls = [
        node for statement in model_assignments
        for node in ast.walk(statement.value)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name) and node.func.id == "UNet"
    ]
    if not top_level_model_calls:
        main_functions = [
            statement for statement in tree.body
            if isinstance(statement, ast.FunctionDef) and statement.name == "main"
            and not statement.args.posonlyargs and not statement.args.args
            and not statement.args.kwonlyargs and statement.args.vararg is None
            and statement.args.kwarg is None
        ]
        guarded_calls = [
            statement.body[0].value
            for statement in tree.body
            if isinstance(statement, ast.If) and not statement.orelse
            and isinstance(statement.test, ast.Compare)
            and isinstance(statement.test.left, ast.Name)
            and statement.test.left.id == "__name__"
            and len(statement.test.ops) == 1
            and isinstance(statement.test.ops[0], ast.Eq)
            and len(statement.test.comparators) == 1
            and isinstance(statement.test.comparators[0], ast.Constant)
            and statement.test.comparators[0].value == "__main__"
            and len(statement.body) == 1
            and isinstance(statement.body[0], ast.Expr)
            and isinstance(statement.body[0].value, ast.Call)
            and isinstance(statement.body[0].value.func, ast.Name)
            and statement.body[0].value.func.id == "main"
            and not statement.body[0].value.args
            and not statement.body[0].value.keywords
        ]
        all_main_calls = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name) and node.func.id == "main"
        ]
        if (
            len(main_functions) != 1 or len(guarded_calls) != 1
            or len(all_main_calls) != 1
            or all_main_calls[0] is not guarded_calls[0]
            or main_functions[0].decorator_list
            or any(
                isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
                and node.id in {"main", "UNet"}
                for node in ast.walk(tree)
            )
            or any(
                isinstance(node, (ast.ClassDef, ast.FunctionDef))
                and node.name in {"main", "UNet"}
                and node is not main_functions[0] and node is not classes[0]
                or isinstance(node, (ast.Import, ast.ImportFrom))
                and any(
                    (alias.asname or alias.name) in {"main", "UNet"}
                    for alias in node.names
                )
                for node in ast.walk(tree)
            )
        ):
            return None
        model_assignments = [
            statement for statement in main_functions[0].body
            if isinstance(statement, (ast.Assign, ast.AnnAssign))
        ]
        if sum(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name) and node.func.id == "UNet"
            for node in ast.walk(tree)
        ) != 1:
            return None
    model_calls = [
        node for statement in model_assignments
        for node in ast.walk(statement.value)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name) and node.func.id == "UNet"
    ]
    if len(model_calls) != 1:
        return None
    model_call = model_calls[0]
    model_names = {
        target.id
        for statement in model_assignments
        if any(node is model_call for node in ast.walk(statement.value))
        for target in (
            statement.targets if isinstance(statement, ast.Assign) else [statement.target]
        )
        if isinstance(target, ast.Name)
    }
    if not top_level_model_calls and (
        len(model_names) != 1
        or sum(
            isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
            and node.id in model_names
            for node in ast.walk(main_functions[0])
        ) != 1
    ):
        return None
    parameters = init.args.args[1:]
    names = [argument.arg for argument in parameters]
    defaults = [None] * (len(names) - len(init.args.defaults)) + [
        _value(value, constants) for value in init.args.defaults
    ]
    values = dict(zip(names, defaults, strict=True))
    if len(model_call.args) > len(names):
        return None
    values.update({name: _value(value, constants) for name, value in zip(names, model_call.args)})
    for keyword in model_call.keywords:
        if keyword.arg not in values:
            return None
        values[keyword.arg] = _value(keyword.value, constants)

    def parameter(*aliases: str) -> int | None:
        found = [values[name] for name in aliases if name in values and values[name] is not None]
        if len(found) != 1 or type(found[0]) is not int:
            return None
        return found[0]

    base = parameter("base", "base_channels")
    if base is None:
        local_bases = [
            _value(statement.value, constants)
            for statement in init.body if isinstance(statement, ast.Assign)
            for target in statement.targets
            if isinstance(target, ast.Name) and target.id in {"b", "base"}
        ]
        if len(local_bases) == 1 and type(local_bases[0]) is int:
            base = local_bases[0]
    in_channels = parameter("in_ch", "cin", "in_channels")
    out_channels = parameter("out_ch", "cout", "out_channels")
    if in_channels is None:
        first_blocks = [
            _value(statement.value.args[0], constants)
            for statement in init.body
            if isinstance(statement, ast.Assign)
            and isinstance(statement.value, ast.Call)
            and len(statement.value.args) >= 2
            and any(
                isinstance(target, ast.Attribute)
                and isinstance(target.value, ast.Name) and target.value.id == "self"
                and target.attr in {"e1", "d1", "enc1", "down1"}
                for target in statement.targets
            )
        ]
        first_blocks = [value for value in first_blocks if type(value) is int and value in {1, 3}]
        if len(first_blocks) == 1 and type(first_blocks[0]) is int:
            in_channels = first_blocks[0]
    if out_channels is None:
        output_blocks = [
            _value(statement.value.args[1], constants)
            for statement in init.body
            if isinstance(statement, ast.Assign)
            and isinstance(statement.value, ast.Call)
            and _call_named(statement.value, "Conv2d")
            and len(statement.value.args) >= 2
            and any(
                isinstance(target, ast.Attribute)
                and isinstance(target.value, ast.Name) and target.value.id == "self"
                and target.attr in {"out", "output", "final", "head"}
                for target in statement.targets
            )
        ]
        if len(output_blocks) == 1 and type(output_blocks[0]) is int:
            out_channels = output_blocks[0]
    sizes = {
        constants[name] for name in ("SIZE", "IMG_SIZE")
        if name in constants and type(constants[name]) is int
    }
    if "S" in constants and type(constants["S"]) is int and any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "cv2"
        and node.func.attr == "resize"
        and len(node.args) >= 2
        and isinstance(node.args[1], ast.Tuple)
        and len(node.args[1].elts) == 2
        and all(isinstance(dim, ast.Name) and dim.id == "S" for dim in node.args[1].elts)
        for node in ast.walk(tree)
    ):
        sizes.add(constants["S"])
    if len(sizes) != 1:
        return None
    side = sizes.pop()
    train_batches = set()
    for statement in ast.walk(tree):
        if not _call_named(statement, "DataLoader"):
            continue
        keywords = {keyword.arg: keyword.value for keyword in statement.keywords}
        if _value(keywords.get("shuffle", ast.Constant(value=False)), constants) is not True:
            continue
        batch = _value(keywords.get("batch_size", ast.Constant(value=None)), constants)
        if type(batch) is int:
            train_batches.add(batch)
    for statement in ast.walk(tree):
        if not isinstance(statement, ast.For) or not isinstance(statement.iter, ast.Call):
            continue
        loop = statement.iter
        if not (
            isinstance(loop.func, ast.Name) and loop.func.id == "range"
            and len(loop.args) == 3 and _value(loop.args[0], constants) == 0
        ):
            continue
        batch = _value(loop.args[2], constants)
        if type(batch) is not int:
            continue
        calls = [node for node in ast.walk(statement) if isinstance(node, ast.Call)]
        if any(
            isinstance(call.func, ast.Name) and call.func.id in model_names
            for call in calls
        ) and any(_call_named(call, "backward") for call in calls) and any(
            _call_named(call, "step") for call in calls
        ):
            train_batches.add(batch)
    if len(train_batches) != 1:
        return None
    batch = train_batches.pop()
    if (
        base is None or in_channels is None or out_channels is None
        or not 8 <= base <= 64 or in_channels not in {1, 3}
        or not 1 <= out_channels <= 8 or not 1 <= batch <= 32
        or not 64 <= side <= 256 or side % (2**depth)
        or batch * in_channels * side * side > 1_500_000
    ):
        return None
    return TrustedUNetProxy(
        depth=depth, base_channels=base, in_channels=in_channels,
        out_channels=out_channels, input_shape=(batch, in_channels, side, side),
    )
