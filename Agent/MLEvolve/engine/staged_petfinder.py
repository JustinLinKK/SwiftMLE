"""Build an opt-in Petfinder CPU-check contract from a real public fixture."""

from __future__ import annotations

import ast
import csv
import json
import os
import shutil
import tempfile
from pathlib import Path


_READ_ONLY_INPUT_RESOLVER = ast.dump(ast.parse(
    "def _resolve_input():\n"
    "    cands = [Path('./input'), Path.cwd() / 'input']\n"
    "    if '__file__' in globals():\n"
    "        here = Path(__file__).resolve().parent\n"
    "        cands += [here / 'input', here.parent / 'input']\n"
    "    for c in cands:\n"
    "        if (c / 'train.csv').exists():\n"
    "            return c\n"
    "    raise FileNotFoundError('input/train.csv not found')\n"
).body[0], include_attributes=False)

_READ_ONLY_FIND_INPUT = ast.dump(ast.parse(
    "def _find_input_dir():\n"
    "    candidates = [BASE_DIR / 'input', BASE_DIR.parent / 'input', "
    "Path('./input'), Path('/kaggle/input/petfinder-pawpularity-score')]\n"
    "    for c in candidates:\n"
    "        if (c / 'train.csv').exists():\n"
    "            return c\n"
    "    return BASE_DIR / 'input'\n"
).body[0], include_attributes=False)
_BASE_DIR_BINDING = ast.dump(ast.parse(
    "BASE_DIR = Path(__file__).resolve().parent\n"
).body[0], include_attributes=False)


def _main_guard(test: ast.expr) -> bool:
    if not isinstance(test, ast.Compare) or len(test.ops) != 1 or len(test.comparators) != 1:
        return False
    if not isinstance(test.ops[0], ast.Eq):
        return False
    sides = (test.left, test.comparators[0])
    return any(isinstance(side, ast.Name) and side.id == "__name__" for side in sides) and any(
        isinstance(side, ast.Constant) and side.value == "__main__" for side in sides
    )


def _adapter_matches_worker_protocol(
    candidate: ast.ClassDef, *, allow_torch_no_grad: bool = False,
) -> bool:
    """Only stage adapters whose call shape matches the CPU worker's contract."""
    if candidate.decorator_list or candidate.bases or candidate.keywords:
        return False
    positional_counts = {
        "build_model": 2,
        "build_optimizer": 3,
        "build_train_batch": 3,
        "build_validation_batch": 3,
        "training_step": 4,
        "validation_step": 4,
    }
    methods = {
        item.name: item for item in candidate.body
        if isinstance(item, ast.FunctionDef)
    }
    if "__new__" in methods:
        return False
    constructor = methods.get("__init__")
    if constructor is not None:
        arguments = constructor.args
        positional = arguments.posonlyargs + arguments.args
        if (
            constructor.decorator_list
            or not positional
            or positional[0].arg != "self"
            or len(positional) - len(arguments.defaults) > 1
            or any(default is None for default in arguments.kw_defaults)
        ):
            return False
    for name, count in positional_counts.items():
        method = methods.get(name)
        if method is None:
            return False
        if method.decorator_list:
            permitted_validation_decorator = (
                name == "validation_step"
                and allow_torch_no_grad
                and len(method.decorator_list) == 1
                and isinstance(method.decorator_list[0], ast.Call)
                and not method.decorator_list[0].args
                and not method.decorator_list[0].keywords
                and isinstance(method.decorator_list[0].func, ast.Attribute)
                and method.decorator_list[0].func.attr == "no_grad"
                and isinstance(method.decorator_list[0].func.value, ast.Name)
                and method.decorator_list[0].func.value.id == "torch"
            )
            if not permitted_validation_decorator:
                return False
        arguments = method.args
        positional = arguments.posonlyargs + arguments.args
        if (
            len(positional) != count
            or not positional
            or positional[0].arg != "self"
            or arguments.vararg is not None
            or arguments.kwarg is not None
            or arguments.kwonlyargs
        ):
            return False
    training_step = methods["training_step"]
    for node in ast.walk(training_step):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Attribute) and node.func.attr in {"backward", "step", "item"}:
            return False
        if isinstance(node.func, ast.Name) and node.func.id in {"float", "int"}:
            return False
    return True


def _safely_importable_with_adapter(source: str) -> bool:
    """Admit a guarded adapter to a bounded CPU import, not to the host Python."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False
    adapters = [
        statement for statement in tree.body
        if isinstance(statement, ast.ClassDef) and statement.name == "CandidateAdapter"
    ]
    torch_bindings = [
        (alias.name, alias.asname)
        for statement in tree.body
        if isinstance(statement, ast.Import)
        for alias in statement.names
        if (alias.asname or alias.name.split(".", 1)[0]) == "torch"
    ]
    torch_bindings.extend(
        (statement.module, alias.asname)
        for statement in tree.body
        if isinstance(statement, ast.ImportFrom)
        for alias in statement.names
        if (alias.asname or alias.name) == "torch"
    )
    trusted_torch_no_grad = (
        torch_bindings == [("torch", None)]
        and not any(
            isinstance(node, ast.Name) and node.id == "torch"
            and isinstance(node.ctx, (ast.Store, ast.Del))
            for node in ast.walk(tree)
        )
        and not any(
            isinstance(statement, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
            and statement.name == "torch"
            for statement in tree.body
        )
    )
    guard = False
    local_functions = {
        statement.name for statement in tree.body
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    resolver = next(
        (statement for statement in tree.body
         if isinstance(statement, ast.FunctionDef) and statement.name == "_resolve_input"),
        None,
    )
    recognized_resolver = (
        sum(isinstance(statement, ast.FunctionDef) and statement.name == "_resolve_input"
            for statement in tree.body) == 1
        and resolver is not None
        and ast.dump(resolver, include_attributes=False) == _READ_ONLY_INPUT_RESOLVER
        and any(
            isinstance(statement, ast.ImportFrom) and statement.module == "pathlib"
            and any(alias.name == "Path" and alias.asname is None for alias in statement.names)
            for statement in tree.body
        )
    )
    find_helpers = [statement for statement in tree.body
                    if isinstance(statement, ast.FunctionDef) and statement.name == "_find_input_dir"]
    base_stores = [node for node in ast.walk(tree) if isinstance(node, ast.Name)
                   and node.id == "BASE_DIR" and isinstance(node.ctx, (ast.Store, ast.Del))]
    path_imports = [(statement.module, alias.name, alias.asname)
                    for statement in ast.walk(tree) if isinstance(statement, ast.ImportFrom)
                    for alias in statement.names
                    if (alias.asname or alias.name) == "Path"]
    recognized_find_input = (
        len(find_helpers) == 1
        and ast.dump(find_helpers[0], include_attributes=False) == _READ_ONLY_FIND_INPUT
        and len(base_stores) == 1
        and any(ast.dump(statement, include_attributes=False) == _BASE_DIR_BINDING
                for statement in tree.body)
        and path_imports == [("pathlib", "Path", None)]
        and not any(isinstance(node, ast.Name) and node.id in {"Path", "_find_input_dir", "__file__"}
                    and isinstance(node.ctx, (ast.Store, ast.Del)) for node in ast.walk(tree))
        and not any(isinstance(statement, (ast.Import, ast.ImportFrom))
                    and any((alias.asname or alias.name.split(".", 1)[0])
                            in {"BASE_DIR", "_find_input_dir", "__file__"}
                            or (isinstance(statement, ast.Import)
                                and (alias.asname or alias.name.split(".", 1)[0]) == "Path")
                            for alias in statement.names) for statement in ast.walk(tree))
        and not any(isinstance(statement, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                    and statement.name in {"Path", "BASE_DIR", "__file__", "_find_input_dir"}
                    and statement is not find_helpers[0] for statement in ast.walk(tree))
        and not any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and node.func.id in {"globals", "locals", "vars", "setattr", "exec", "eval", "__import__"}
                    for node in ast.walk(tree))
        and not any(isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
                    and node.value.id == "Path" and isinstance(node.ctx, (ast.Store, ast.Del))
                    for node in ast.walk(tree))
        and not any(isinstance(statement, ast.ImportFrom)
                    and any(alias.name == "*" for alias in statement.names)
                    for statement in ast.walk(tree))
    )
    for statement in tree.body:
        if isinstance(statement, ast.If) and _main_guard(statement.test):
            guard = True
            continue
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(statement, (ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith)):
            return False
        if recognized_resolver and any(
            isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
            and node.id in {"Path", "_resolve_input"}
            for node in ast.walk(statement)
        ):
            return False
        for node in ast.walk(statement):
            if not isinstance(node, ast.Call):
                continue
            function = node.func
            if isinstance(function, ast.Name) and (
                (function.id in local_functions
                 and not (function.id == "_resolve_input" and recognized_resolver)
                 and not (function.id == "_find_input_dir" and recognized_find_input
                          and not node.args and not node.keywords))
                or function.id in {"eval", "exec", "main", "train", "fit", "run"}
            ):
                return False
            if isinstance(function, ast.Attribute) and function.attr in {
                "fit", "train", "run", "execute", "backward", "step", "system", "popen", "Popen",
            }:
                return False
    return (
        len(adapters) == 1
        and _adapter_matches_worker_protocol(
            adapters[0], allow_torch_no_grad=trusted_torch_no_grad,
        )
        and guard
    )


def _real_rows(data_dir: Path) -> list[tuple[dict[str, str], Path]]:
    csv_path = data_dir / "train.csv"
    images = data_dir / "train"
    try:
        with csv_path.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames or "Id" not in reader.fieldnames or "Pawpularity" not in reader.fieldnames:
                return []
            selected = []
            for row in reader:
                identifier = row.get("Id", "")
                if not identifier or Path(identifier).name != identifier:
                    continue
                image = images / f"{identifier}.jpg"
                if image.is_file() and image.stat().st_size > 0:
                    selected.append((row, image))
                if len(selected) == 2:
                    return selected
    except OSError:
        return []
    return []


def prepare_petfinder_manifest(
    candidate_source: Path, node_id: str, data_dir: Path, workspace: Path,
) -> Path | None:
    """Return a per-node manifest, or None when an honest CPU adapter is unavailable."""
    if not node_id or Path(node_id).name != node_id:
        return None
    source = Path(candidate_source).resolve()
    root = Path(workspace).resolve()
    try:
        source.relative_to(root)
    except ValueError:
        return None
    if source.name != "runfile.py":
        return None
    try:
        source_text = source.read_text(encoding="utf-8")
        if not _safely_importable_with_adapter(source_text):
            return None
        tree = ast.parse(source_text)
    except OSError:
        return None
    adapter = next(
        statement for statement in tree.body
        if isinstance(statement, ast.ClassDef) and statement.name == "CandidateAdapter"
    )
    constructor = next(
        (statement for statement in adapter.body
         if isinstance(statement, ast.FunctionDef) and statement.name == "__init__"),
        None,
    )
    adapter_size_bindings = [
        statement.value
        for statement in (constructor.body if constructor is not None else [])
        if isinstance(statement, ast.Assign)
        and any(
            isinstance(target, ast.Attribute)
            and isinstance(target.value, ast.Name)
            and target.value.id == "self"
            and target.attr in {"image_size", "img_size"}
            for target in statement.targets
        )
    ]
    if len(adapter_size_bindings) > 1:
        return None
    binding = adapter_size_bindings[0] if adapter_size_bindings else ast.Name(id="IMG_SIZE", ctx=ast.Load())
    if isinstance(binding, ast.Name):
        image_constant = binding.id
        if image_constant not in {"IMG_SIZE", "DEFAULT_IMAGE_SIZE", "BATCH_IMAGE_SIZE"}:
            return None
        image_assignments = [
            statement for statement in tree.body
            if isinstance(statement, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == image_constant
                    for target in statement.targets)
        ]
        image_stores = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.Name) and node.id == image_constant
            and isinstance(node.ctx, ast.Store)
        ]
        if len(image_assignments) != 1 or len(image_stores) != 1:
            return None
        image_value = image_assignments[0].value
    elif (
        isinstance(binding, ast.Subscript)
        and isinstance(binding.value, ast.Name) and binding.value.id == "MODEL_CONFIG"
        and isinstance(binding.slice, ast.Constant) and binding.slice.value == "img_size"
    ):
        config_assignments = [
            statement for statement in tree.body
            if isinstance(statement, ast.Assign)
            and len(statement.targets) == 1
            and isinstance(statement.targets[0], ast.Name)
            and statement.targets[0].id == "MODEL_CONFIG"
        ]
        config_stores = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.Name) and node.id == "MODEL_CONFIG"
            and isinstance(node.ctx, ast.Store)
        ]
        config_mutations = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name) and node.value.id == "MODEL_CONFIG"
            and isinstance(node.ctx, (ast.Store, ast.Del))
        ]
        if len(config_assignments) != 1 or len(config_stores) != 1 or config_mutations:
            return None
        config = config_assignments[0].value
        if not isinstance(config, ast.Dict) or any(key is None for key in config.keys):
            return None
        image_values = [
            value for key, value in zip(config.keys, config.values)
            if isinstance(key, ast.Constant) and key.value == "img_size"
        ]
        if len(image_values) != 1:
            return None
        image_value = image_values[0]
    else:
        return None
    if (not isinstance(image_value, ast.Constant)
            or type(image_value.value) is not int
            or not 16 <= image_value.value <= 1024):
        return None
    image_size = image_value.value
    selected = _real_rows(Path(data_dir))
    if len(selected) != 2:
        return None
    fixture = source.parent / "fixture"
    manifest = source.parent / "preflight.yaml"
    if fixture.exists() or manifest.exists():
        return None  # A reused node must not silently overwrite its prior evidence.
    with tempfile.TemporaryDirectory(prefix="petfinder-fixture-", dir=source.parent) as temporary:
        prepared = Path(temporary) / "fixture"
        (prepared / "train").mkdir(parents=True)
        with (prepared / "train.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(selected[0][0]))
            writer.writeheader()
            for row, image in selected:
                writer.writerow(row)
                shutil.copy2(image, prepared / "train" / image.name)
                shutil.copy2(image, prepared / image.name)
        os.replace(prepared, fixture)
    config = {
        "schema_version": 1,
        "candidate": {"id": node_id, "root": ".", "adapter": "runfile:CandidateAdapter"},
        "task": {
            "name": "petfinder-pawpularity-score", "fixture_root": "./fixture",
            # Images are the source data, not necessarily the model input.
            # A valid adapter may extract tabular features before training.
            "target_dtype": "float32",
        },
        "scenarios": {
            # A singleton tail is not established by the public-data fixture.
            "train_batch_sizes": [2], "test_last_batch": False, "last_batch_size": 1,
            "run_validation": True,
            "input_shapes": {"normal": [3, image_size, image_size]},
            "fixture": {"image": [3, image_size, image_size], "tabular": [12]},
            "precision": ["fp32"], "cpu_epochs": 2,
        },
        "target": {"profile": "nvidia/a10g_23028mib"},
        "execution": {
            "abstract_timeout_seconds": 20, "cpu_timeout_seconds": 90,
            "maximum_cpu_memory_mb": 6144, "maximum_processes": 64,
            "disable_network": True, "cache": False, "max_workers": 1, "cpu_threads": 1,
            "allow_real_cpu_abstract_fallback": True,
            "shape_reduction": {"mode": "auto", "width_factor": 0.5, "minimum_width": 16},
        },
        "policy": {"mode": "balanced"},
    }
    manifest.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return manifest
