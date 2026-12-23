"""Contract-based Model Preflight v0.4.x coordinator for MLEvolve."""

from __future__ import annotations

import ast
import copy
import hashlib
import importlib.metadata
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_V3_SRC = _PROJECT_ROOT / "nn-model-preflight-checker" / "src"


def _ensure_v3_on_path() -> None:
    package_path = (_V3_SRC / "model_preflight" / "__init__.py").resolve()
    if not package_path.is_file():
        raise ImportError(f"Pinned model_preflight checkout is missing: {_V3_SRC}")
    src_str = str(_V3_SRC)
    if src_str in sys.path:
        sys.path.remove(src_str)
    sys.path.insert(0, src_str)
    existing = sys.modules.get("model_preflight")
    if existing is not None:
        version = getattr(existing, "__version__", "")
        if (not str(version).startswith("0.4.")
                or Path(getattr(existing, "__file__", "") or "").resolve() != package_path):
            for mod_name in list(sys.modules):
                if mod_name == "model_preflight" or mod_name.startswith("model_preflight."):
                    del sys.modules[mod_name]


_ensure_v3_on_path()

import model_preflight  # noqa: E402
from model_preflight import CheckUpdate, PreflightService, PreflightSubmission  # noqa: E402
from model_preflight.manifest.submission import (  # noqa: E402
    _identity as _mp_path_identity,
    current_worker_identity,
)

if (not str(getattr(model_preflight, "__version__", "")).startswith("0.4.")
        or Path(model_preflight.__file__).resolve() != (_V3_SRC / "model_preflight" / "__init__.py").resolve()):
    raise ImportError(
        f"Expected model_preflight 0.4.x from {_V3_SRC}, got {model_preflight.__version__!r}"
    )

VALIDATED_STATUSES = frozenset({"PASS", "PASS_WITH_RISK"})
PROVISIONAL_STATUSES = frozenset({"PASS_INCONCLUSIVE"})
ADMITTED_STATUSES = VALIDATED_STATUSES | PROVISIONAL_STATUSES
REJECTED_STATUSES = frozenset({"FAIL", "BLOCK_INCONCLUSIVE"})
ALL_STATUSES = ADMITTED_STATUSES | REJECTED_STATUSES


def _safe_id(node_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", str(node_id))


def _eval_static_ast(node: ast.AST, consts: dict[str, Any]) -> Any:
    """Safely evaluate static literal expressions and prior module constants via AST only."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        if node.id in consts:
            return copy.deepcopy(consts[node.id])
        raise ValueError(f"unknown static identifier {node.id!r}")
    if isinstance(node, ast.List):
        return [_eval_static_ast(elt, consts) for elt in node.elts]
    if isinstance(node, ast.Tuple):
        return tuple(_eval_static_ast(elt, consts) for elt in node.elts)
    if isinstance(node, ast.Set):
        return {_eval_static_ast(elt, consts) for elt in node.elts}
    if isinstance(node, ast.Dict):
        out: dict[Any, Any] = {}
        for k_node, v_node in zip(node.keys, node.values):
            if k_node is None:
                unpacked = _eval_static_ast(v_node, consts)
                if not isinstance(unpacked, dict):
                    raise ValueError("dict unpacking requires a dictionary")
                out.update(unpacked)
            else:
                out[_eval_static_ast(k_node, consts)] = _eval_static_ast(v_node, consts)
        return out
    if isinstance(node, ast.UnaryOp):
        operand = _eval_static_ast(node.operand, consts)
        if not isinstance(operand, (int, float)) or isinstance(operand, bool):
            raise ValueError("unary operator requires numeric operand")
        if isinstance(node.op, ast.UAdd):
            return +operand
        if isinstance(node.op, ast.USub):
            return -operand
        raise ValueError(f"unsupported unary operator: {type(node.op).__name__}")
    if isinstance(node, ast.BinOp):
        left = _eval_static_ast(node.left, consts)
        right = _eval_static_ast(node.right, consts)
        if (
            isinstance(node.op, ast.Add)
            and type(left) is type(right)
            and isinstance(left, (str, list, tuple))
        ):
            return left + right
        if (
            isinstance(left, (int, float))
            and not isinstance(left, bool)
            and isinstance(right, (int, float))
            and not isinstance(right, bool)
        ):
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.FloorDiv) and right != 0:
                return left // right
            if isinstance(node.op, ast.Div) and right != 0:
                return left / right
        raise ValueError(f"unsupported binary operation: {type(node.op).__name__}")
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "len"
        and len(node.args) == 1
        and not node.keywords
    ):
        arg = _eval_static_ast(node.args[0], consts)
        if isinstance(arg, (list, tuple, dict, set, str)):
            return len(arg)
        raise ValueError("len() argument must be a static sequence, mapping, or string")
    raise ValueError(f"unsupported static expression: {ast.dump(node)}")


def extract_preflight_submission(code: str) -> tuple[dict[str, Any] | None, str | None]:
    """Parse top-level literal PREFLIGHT_SUBMISSION via AST without importing code."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return None, f"SUB001: candidate syntax error before contract parsing: {exc}"

    consts: dict[str, Any] = {}
    matched_entries: list[tuple[ast.expr, dict[str, Any]]] = []
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            target_id = stmt.targets[0].id
            if target_id == "PREFLIGHT_SUBMISSION":
                matched_entries.append((stmt.value, dict(consts)))
            else:
                try:
                    consts[target_id] = _eval_static_ast(stmt.value, consts)
                except ValueError:
                    consts.pop(target_id, None)
        elif isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name) and target.id == "PREFLIGHT_SUBMISSION":
                    matched_entries.append((stmt.value, dict(consts)))
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
            target_id = stmt.target.id
            if target_id == "PREFLIGHT_SUBMISSION":
                matched_entries.append((stmt.value, dict(consts)))
            else:
                try:
                    consts[target_id] = _eval_static_ast(stmt.value, consts)
                except ValueError:
                    consts.pop(target_id, None)

    if not matched_entries:
        return None, "SUB001: missing top-level literal PREFLIGHT_SUBMISSION dictionary"

    target_node, snapshot_consts = matched_entries[-1]
    try:
        value = _eval_static_ast(target_node, snapshot_consts)
    except (ValueError, SyntaxError, TypeError) as exc:
        return None, f"SUB001: PREFLIGHT_SUBMISSION must be a pure literal dictionary: {exc}"

    if not isinstance(value, dict):
        return None, "SUB001: PREFLIGHT_SUBMISSION must be a dictionary"
    return value, None


_DIST_TO_IMPORT = {
    "scikit-learn": "sklearn",
    "pyyaml": "yaml",
    "pillow": "PIL",
    "opencv-python": "cv2",
    "beautifulsoup4": "bs4",
}
_IMPORT_TO_DIST = {imp.lower(): dist for dist, imp in _DIST_TO_IMPORT.items()}
_HASHED_ASSET_KINDS = frozenset({"checkpoint", "tokenizer", "cache"})


def _resolve_dependency_entry(item: Any) -> Any:
    """Resolve PyPI dist name, import name, and installed version for common aliases."""
    if isinstance(item, str):
        raw_name = item.strip()
        dist_name = _IMPORT_TO_DIST.get(raw_name.lower(), raw_name)
        import_name = _DIST_TO_IMPORT.get(dist_name.lower(), raw_name.replace("-", "_"))
        try:
            ver = importlib.metadata.version(dist_name)
        except importlib.metadata.PackageNotFoundError:
            ver = "missing"
        return {"name": dist_name, "version": ver, "import_name": import_name}
    if isinstance(item, dict):
        entry = dict(item)
        raw_name = str(entry.get("name", "")).strip()
        dist_name = _IMPORT_TO_DIST.get(raw_name.lower(), raw_name)
        entry["name"] = dist_name
        if not entry.get("import_name") and dist_name.lower() in _DIST_TO_IMPORT:
            entry["import_name"] = _DIST_TO_IMPORT[dist_name.lower()]
        elif dist_name != raw_name and not entry.get("import_name"):
            entry["import_name"] = raw_name
        if not entry.get("version") or entry.get("version") == "auto":
            try:
                entry["version"] = importlib.metadata.version(dist_name)
            except importlib.metadata.PackageNotFoundError:
                entry["version"] = "missing"
        return entry
    return item


def _normalize_target(
    *,
    kind: str,
    device: str,
    declared_target: dict[str, Any] | None,
    target_gpu_name: str | None,
    target_software: dict[str, str | None] | None,
    requires_triton: bool = False,
) -> tuple[str, dict[str, Any], bool]:
    """Resolve target profile + target_environment without querying local CUDA."""
    requires_gpu = not (kind == "cpu" and device == "cpu")
    target_env = copy.deepcopy(declared_target) if isinstance(declared_target, dict) else {}

    if not requires_gpu:
        target_env.setdefault("device", "cpu")
        platform = target_env.setdefault("platform", {})
        platform.setdefault("os", "linux")
        return "cpu", target_env, False

    target_env.setdefault("device", "cuda")
    platform = target_env.setdefault("platform", {})
    if not requires_triton:
        platform.setdefault("os", "linux")

    gpu_dict = target_env.setdefault("gpu", {})
    raw_gpu_hint = (
        gpu_dict.get("name")
        or target_gpu_name
        or os.environ.get("LIGHTNING_TARGET_GPU_NAME")
        or os.environ.get("MLEVOLVE_HWKG_HARDWARE_ID")
        or ""
    ).strip()
    if requires_triton and raw_gpu_hint:
        gpu_dict.setdefault("name", raw_gpu_hint)
    lowered = raw_gpu_hint.lower()

    if "a100" in lowered:
        profile = "nvidia/a100_80gb"
        gpu_dict.setdefault("name", "NVIDIA A100-80GB")
    elif "a10" in lowered:
        profile = "nvidia/a10_24gb"
        gpu_dict.setdefault("name", "NVIDIA A10")
    elif "h100" in lowered:
        profile = "nvidia/h100_80gb"
        gpu_dict.setdefault("name", "NVIDIA H100")
    elif "l40s" in lowered:
        profile = "nvidia/l40s_48gb"
        gpu_dict.setdefault("name", "NVIDIA L40S")
    elif "v100" in lowered:
        profile = "nvidia/v100_32gb"
        gpu_dict.setdefault("name", "Tesla V100")
    elif "b200" in lowered:
        profile = "nvidia/b200_180gb"
        gpu_dict.setdefault("name", "NVIDIA B200")
    else:
        # Leave unmapped custom GPU name intact so target_checker validates or flags it.
        profile = "nvidia/a10_24gb"
        if raw_gpu_hint:
            gpu_dict.setdefault("name", raw_gpu_hint)
        elif not requires_triton:
            gpu_dict.setdefault("name", "NVIDIA A10")

    software = target_env.setdefault("software", {})
    if isinstance(target_software, dict):
        for key, val in target_software.items():
            software.setdefault(key, val)
    if not requires_triton:
        _populate_default_software(software)
    return "unknown" if requires_triton else profile, target_env, True


def _populate_default_software(software: dict[str, Any]) -> None:
    if "torch" not in software:
        try:
            software["torch"] = importlib.metadata.version("torch").split("+")[0]
        except importlib.metadata.PackageNotFoundError:
            software["torch"] = "2.5.1"
    if "torch_cuda_build" not in software:
        try:
            import torch  # noqa: PLC0415

            software["torch_cuda_build"] = getattr(torch.version, "cuda", None) or "12.4"
        except Exception:
            software["torch_cuda_build"] = "12.4"
    if "cuda_runtime" not in software:
        software["cuda_runtime"] = str(software.get("torch_cuda_build") or "12.4")
    if "driver" not in software:
        driver_env = os.environ.get("LIGHTNING_TARGET_DRIVER_VERSION", "").strip()
        if not driver_env:
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                    text=True,
                    timeout=3,
                    stderr=subprocess.DEVNULL,
                ).strip()
                driver_env = out.splitlines()[0].strip() if out else ""
            except Exception:
                driver_env = ""
        software["driver"] = driver_env or "560.35.03"


def _resolve_resource_path(raw_path: str, *, run_wd: Path, data_dir: Path) -> str:
    candidate = Path(raw_path).expanduser()
    if candidate.is_absolute():
        return str(candidate)
    wd_candidate = (run_wd / candidate).resolve()
    if wd_candidate.exists():
        return str(wd_candidate)
    # Allow shorthand like "./input/train.csv" or "train.csv" relative to data_dir if ./input is absent.
    rel_parts = candidate.parts
    if len(rel_parts) >= 2 and rel_parts[0] == "input":
        sub = Path(*rel_parts[1:])
        data_candidate = (data_dir / sub).resolve()
        if data_candidate.exists():
            return str(data_candidate)
    direct_data = (data_dir / candidate).resolve()
    if direct_data.exists():
        return str(direct_data)
    return str(wd_candidate)


def _rewrite_module_ref(ref: str, *, default_module: str, existing_modules: set[str]) -> str:
    if not isinstance(ref, str) or ":" not in ref:
        return ref
    mod, qual = ref.split(":", 1)
    if mod in existing_modules:
        return ref
    if mod in {"candidate", "__main__", "solution", "runfile"}:
        return f"{default_module}:{qual}"
    return ref


_ALLOWED_SETTINGS_KEYS = frozenset({
    "seed",
    "train_batch_size",
    "cpu_batch_size",
    "train_accumulation_steps",
    "cpu_accumulation_steps",
    "cpu_validation_batch_size",
    "cpu_execute_full_workflow",
    "precision",
    "device",
    "parameters",
})

_BATCH_DIM_ALIASES = frozenset({"b", "batch", "batch_size", "bs", "n"})


def _normalize_tensor_shape_spec(shape: Any) -> Any:
    if not isinstance(shape, list):
        return shape
    normalized: list[Any] = []
    for dim in shape:
        if dim is None:
            normalized.append(None)
        elif isinstance(dim, int) and not isinstance(dim, bool) and dim >= 1:
            normalized.append(dim)
        elif isinstance(dim, str):
            normalized.append("batch" if dim.strip().lower() in _BATCH_DIM_ALIASES else None)
        else:
            normalized.append(None)
    return normalized


_DYNAMIC_SEQ_FEATURES = frozenset({"input_ids", "attention_mask", "token_type_ids", "position_ids"})


def _normalize_tensor_shapes(inputs_cfg: Any) -> None:
    if not isinstance(inputs_cfg, dict):
        return
    features = inputs_cfg.get("features")
    if isinstance(features, dict):
        for name, spec in features.items():
            if not isinstance(spec, dict):
                continue
            if spec.get("dtype") == "str":
                spec["dtype"] = "string"
            if "shape" in spec:
                norm = _normalize_tensor_shape_spec(spec["shape"])
                if (
                    name in _DYNAMIC_SEQ_FEATURES
                    and isinstance(norm, list)
                    and len(norm) == 2
                    and norm[0] == "batch"
                    and isinstance(norm[1], int)
                ):
                    norm[1] = None
                spec["shape"] = norm
    target = inputs_cfg.get("target")
    if isinstance(target, dict):
        if target.get("dtype") == "str":
            target["dtype"] = "string"
        if "shape" in target:
            target["shape"] = _normalize_tensor_shape_spec(target["shape"])


def build_v3_manifest(
    *,
    source_path: Path,
    code: str,
    node_id: str,
    task_name: str,
    data_dir: Path,
    run_wd: Path,
    target_gpu_name: str | None = None,
    cpu_timeout_seconds: int = 300,
    reduced_workload: bool = True,
    target_software: dict[str, str | None] | None = None,
) -> tuple[Path | None, dict[str, Any]]:
    """Build and write a worker-bound v0.4.x manifest without importing candidate code."""
    source_resolved = source_path.resolve()
    source_bytes = source_resolved.read_bytes()
    source_sha = hashlib.sha256(source_bytes).hexdigest()

    raw_contract, parse_err = extract_preflight_submission(code)
    if raw_contract is None:
        return None, {
            "source_sha256": source_sha,
            "contract_issues": [parse_err or "SUB001: missing PREFLIGHT_SUBMISSION"],
            "requires_gpu": True,
        }

    submission = copy.deepcopy(raw_contract)
    submission.setdefault("version", 1)
    kind = str(submission.get("kind", "pytorch"))
    operators = submission.get("operators")
    has_triton_operators = isinstance(operators, dict) and any(
        isinstance(operator, dict) and operator.get("backend") == "triton"
        for operator in operators.values()
    )
    settings = submission.setdefault("settings", {})
    if not isinstance(settings, dict):
        return None, {
            "source_sha256": source_sha,
            "contract_issues": ["SUB001: submission.settings must be a dictionary"],
            "requires_gpu": True,
        }
    params = settings.get("parameters")
    if not isinstance(params, dict):
        params = {}
    extra_settings = [k for k in list(settings) if k not in _ALLOWED_SETTINGS_KEYS]
    for k in extra_settings:
        params.setdefault(k, settings.pop(k))
    settings["parameters"] = params
    device = str(settings.get("device") or ("cuda" if kind in {"pytorch", "triton"} else "cpu"))
    settings.setdefault("device", device)
    settings.setdefault("seed", 42)
    settings.setdefault("train_batch_size", 16)
    settings.setdefault("cpu_batch_size", 2)
    settings.setdefault("precision", "fp32")

    safe = _safe_id(node_id)
    work_root = run_wd.resolve()
    preflight_dir = work_root / "preflight" / safe / source_sha[:12]
    output_dir = preflight_dir / "output"
    scratch_dir = preflight_dir / "scratch"
    output_dir.mkdir(parents=True, exist_ok=True)
    scratch_dir.mkdir(parents=True, exist_ok=True)

    candidate_root = source_resolved.parent
    module_stem = source_resolved.stem

    # Bind code_files to real SHA-256 digests without inventing missing files.
    declared_code_files = submission.get("code_files")
    bound_code_files: list[dict[str, str]] = []
    seen_code_paths: set[Path] = set()
    if isinstance(declared_code_files, list):
        for entry in declared_code_files:
            if isinstance(entry, str):
                p = (candidate_root / entry).resolve()
                digest = hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else "0" * 64
                if p not in seen_code_paths:
                    bound_code_files.append({"path": str(p), "sha256": digest})
                    seen_code_paths.add(p)
            elif isinstance(entry, dict) and entry.get("path"):
                raw_p = str(entry["path"])
                p = Path(raw_p).resolve() if Path(raw_p).is_absolute() else (candidate_root / raw_p).resolve()
                # Preserve explicit mismatched sha256 if caller intentionally supplied one?
                # No: framework computes code hashes of staged candidate files; only real files hash cleanly.
                digest = (
                    entry["sha256"]
                    if isinstance(entry.get("sha256"), str)
                    and re.fullmatch(r"[a-f0-9]{64}", entry["sha256"])
                    and not entry.get("_auto_hash", False)
                    else (hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else "0" * 64)
                )
                if p not in seen_code_paths:
                    bound_code_files.append({"path": str(p), "sha256": digest})
                    seen_code_paths.add(p)
    if source_resolved not in seen_code_paths:
        bound_code_files.insert(0, {"path": str(source_resolved), "sha256": source_sha})
    submission["code_files"] = bound_code_files

    existing_modules = {Path(item["path"]).stem for item in bound_code_files}
    if "entrypoint" in submission and isinstance(submission["entrypoint"], str):
        submission["entrypoint"] = _rewrite_module_ref(
            submission["entrypoint"], default_module=module_stem, existing_modules=existing_modules
        )
    if isinstance(submission.get("pipeline"), dict):
        submission["pipeline"] = {
            k: _rewrite_module_ref(v, default_module=module_stem, existing_modules=existing_modules)
            for k, v in submission["pipeline"].items()
        }
    if isinstance(operators, dict):
        for operator in operators.values():
            if not isinstance(operator, dict):
                continue
            for key in ("implementation", "cpu_reference"):
                if key in operator:
                    operator[key] = _rewrite_module_ref(
                        operator[key], default_module=module_stem, existing_modules=existing_modules
                    )
            triton = operator.get("triton")
            if not isinstance(triton, dict):
                continue
            if isinstance(triton.get("kernels"), list):
                triton["kernels"] = [
                    _rewrite_module_ref(ref, default_module=module_stem, existing_modules=existing_modules)
                    for ref in triton["kernels"]
                ]
            if isinstance(triton.get("configurations"), dict):
                configurations = {}
                for ref, config in triton["configurations"].items():
                    rewritten = _rewrite_module_ref(
                        ref, default_module=module_stem, existing_modules=existing_modules
                    )
                    if rewritten in configurations and configurations[rewritten] != config:
                        return None, {
                            "source_sha256": source_sha,
                            "contract_issues": [f"SUB001: conflicting Triton configurations for {rewritten}"],
                            "requires_gpu": True,
                        }
                    configurations[rewritten] = config
                triton["configurations"] = configurations

    submission["worker"] = current_worker_identity()
    submission["paths"] = {
        "workdir": str(work_root),
        "output_dir": str(output_dir),
        "scratch_dir": str(scratch_dir),
    }

    # Resolve dependency versions when omitted/auto; preserve explicit versions so mismatches fail setup.
    deps = submission.get("dependencies")
    if deps is None:
        deps = []
        submission["dependencies"] = deps
    if isinstance(deps, list):
        required_triton = {"torch", "triton", "numpy"} if has_triton_operators else set()
        submission["dependencies"] = [
            dict(item) if (isinstance(item, dict)
                           and str(item.get("name", "")).lower().replace("_", "-") in required_triton
                           and ("version" in item and item["version"] != "auto"
                                or not item.get("required", True)))
            else _resolve_dependency_entry(item)
            for item in deps
        ]
        declared_names = {str(item.get("name", "")).lower().replace("_", "-")
                          for item in submission["dependencies"] if isinstance(item, dict)}
        for name in sorted(required_triton - declared_names):
            submission["dependencies"].append({**_resolve_dependency_entry(name), "required": True})

    # Resolve declared resource paths without substituting synthetic fixtures.
    resources = submission.get("resources")
    if resources is None:
        submission["resources"] = []
    elif isinstance(resources, list):
        resolved_res = []
        for item in resources:
            if isinstance(item, dict) and isinstance(item.get("path"), str):
                entry = dict(item)
                resolved_path = _resolve_resource_path(entry["path"], run_wd=work_root, data_dir=data_dir)
                entry["path"] = resolved_path
                res_kind = str(entry.get("kind", "")).strip().lower()
                is_required = bool(entry.get("required", True))
                has_version = bool(entry.get("sha256")) or (
                    bool(entry.get("version")) and bool(entry.get("version_file"))
                )
                if res_kind in _HASHED_ASSET_KINDS and is_required and not has_version:
                    asset_path = Path(resolved_path)
                    if asset_path.is_file() or asset_path.is_dir():
                        try:
                            entry["sha256"] = _mp_path_identity(asset_path)
                        except OSError:
                            pass
                resolved_res.append(entry)
            else:
                resolved_res.append(item)
        submission["resources"] = resolved_res

    inputs_cfg = submission.get("inputs")
    if isinstance(inputs_cfg, dict):
        if "source" not in inputs_cfg and submission.get("resources"):
            inputs_cfg["source"] = "files"
        _normalize_tensor_shapes(inputs_cfg)

    target_profile, target_env, requires_gpu = _normalize_target(
        kind=kind,
        device=device,
        declared_target=submission.get("target_environment"),
        target_gpu_name=target_gpu_name,
        target_software=target_software,
        requires_triton=kind == "triton" or has_triton_operators,
    )
    submission["target_environment"] = target_env
    if requires_gpu and "requirements" not in submission:
        submission["requirements"] = {}

    capped_timeout = float(min(300, max(1, int(cpu_timeout_seconds))))
    train_bs = int(settings.get("train_batch_size") or 16)
    cpu_bs = int(settings.get("cpu_batch_size") or 2)
    precision = str(settings.get("precision") or "fp32")

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "candidate": {
            "id": f"mlevolve-{safe}",
            "root": str(candidate_root),
            "kind": kind if kind in {"pytorch", "cpu", "triton"} else "pytorch",
        },
        "task": {"name": str(task_name or "mlevolve_task")},
        "scenarios": {
            "train_batch_sizes": sorted({max(1, cpu_bs), max(1, train_bs)}),
            "precision": [precision] if precision in {"fp32", "fp16", "bf16", "tf32", "fp8", "nvfp4"} else ["fp32"],
        },
        "target": {"profile": target_profile},
        "submission": submission,
        "execution": {
            "reduced_workload": bool(reduced_workload),
            "total_timeout_seconds": capped_timeout,
            "cpu_timeout_seconds": capped_timeout,
            "maximum_cpu_memory_mb": 12288,
            "maximum_processes": 512,
            "cache": False,
        },
    }

    manifest_path = source_resolved.parent / "preflight_v3.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path, {
        "source_sha256": source_sha,
        "contract_issues": [],
        "requires_gpu": requires_gpu,
        "target_profile": target_profile,
        "preflight_dir": str(preflight_dir),
    }


def _collect_diagnostics(update: CheckUpdate) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if update.static_result is not None:
        items.extend(d.to_dict() for d in update.static_result.diagnostics)
    if update.report is not None:
        items = [d.to_dict() for d in update.report.diagnostics]
    if update.error:
        items.append({"code": update.error.get("code", "CHK_ERROR"), "message": update.error.get("message", "")})
    return items


def classify_v3_update(update: CheckUpdate) -> dict[str, Any]:
    """Normalize a model_preflight 0.4.x CheckUpdate into explicit separate status fields."""
    raw_status = str(getattr(update, "status", "") or "")
    raw_allowed = getattr(update, "admission_allowed", None)

    if raw_status not in ALL_STATUSES or not isinstance(raw_allowed, bool):
        return {
            "checker_status": "BLOCK_INCONCLUSIVE",
            "raw_status": raw_status or "UNKNOWN",
            "admission_allowed": False,
            "validated": False,
            "provisional": False,
            "terminal": True,
            "request_id": getattr(update, "request_id", None),
            "candidate_hash": getattr(update, "candidate_hash", None),
            "manifest_hash": getattr(update, "manifest_hash", None),
            "diagnostics": [
                {"code": "SUB001", "message": f"malformed or unknown checker state: {raw_status!r}"}
            ],
            "report": update.report.to_dict() if getattr(update, "report", None) else None,
        }

    # Fail closed if status and admission_allowed contradict each other.
    if raw_status in ADMITTED_STATUSES and raw_allowed:
        admission_allowed = True
        checker_status = raw_status
    elif raw_status in REJECTED_STATUSES and not raw_allowed:
        admission_allowed = False
        checker_status = raw_status
    else:
        admission_allowed = False
        checker_status = "FAIL" if raw_status == "FAIL" else "BLOCK_INCONCLUSIVE"

    validated = checker_status in VALIDATED_STATUSES
    provisional = checker_status in PROVISIONAL_STATUSES
    return {
        "checker_status": checker_status,
        "raw_status": raw_status,
        "admission_allowed": admission_allowed,
        "validated": validated,
        "provisional": provisional,
        "terminal": bool(update.terminal),
        "request_id": update.request_id,
        "candidate_hash": update.candidate_hash,
        "manifest_hash": update.manifest_hash,
        "diagnostics": _collect_diagnostics(update),
        "report": update.report.to_dict() if update.report is not None else None,
    }


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")


class V3PreflightHandle:
    """Revision-bound handle wrapping PreflightSubmission and journaling lifecycle."""

    def __init__(
        self,
        *,
        coordinator: PreflightV3Coordinator,
        node_id: str,
        source_sha256: str,
        manifest_path: Path | None,
        events_path: Path,
        requires_gpu: bool,
        submission: PreflightSubmission | None,
        initial_decision: dict[str, Any],
    ) -> None:
        self._coordinator = coordinator
        self.node_id = str(node_id)
        self.source_sha256 = source_sha256
        self.manifest_path = manifest_path
        self.events_path = events_path
        self.requires_gpu = requires_gpu
        self._submission = submission
        self.initial_decision = initial_decision
        self._latest_decision = initial_decision
        self._terminal_recorded = bool(initial_decision.get("terminal"))
        self._lock = threading.Lock()
        self.submitted_at = time.monotonic()

    @property
    def static_report(self) -> dict[str, Any]:
        """Summary dict compatible with code_review_agent's static_report parameter."""
        return {
            "admitted": bool(self.initial_decision.get("admission_allowed")),
            "checker_status": self.initial_decision.get("checker_status"),
            "provisional": bool(self.initial_decision.get("provisional")),
            "diagnostics": list(self.initial_decision.get("diagnostics") or []),
            "contract_sha256": self.initial_decision.get("manifest_hash"),
        }

    def poll(self) -> dict[str, Any]:
        """Nonblocking poll; journals terminal event once when active startup finishes."""
        with self._lock:
            if self._terminal_recorded or self._submission is None:
                return self._latest_decision
            update = self._submission.poll()
            if not update.terminal:
                return self._latest_decision
            decision = classify_v3_update(update)
            self._latest_decision = decision
            self._terminal_recorded = True
            _append_jsonl(self.events_path, update.to_dict())
            return decision

    def cancel(self, reason: str = "execution_finished") -> bool:
        """Cancel underlying worker process group if still active."""
        with self._lock:
            if self._submission is None:
                return False
            cancelled = self._submission.cancel(reason)
            if cancelled:
                _append_jsonl(
                    self.events_path,
                    {
                        "event_schema_version": 2,
                        "request_id": self._latest_decision.get("request_id"),
                        "candidate_id": f"mlevolve-{_safe_id(self.node_id)}",
                        "status": self._latest_decision.get("checker_status"),
                        "terminal": True,
                        "cancelled": True,
                        "cancel_reason": reason,
                    },
                )
            return cancelled

    def discard(self) -> None:
        self.cancel("code_modified_or_discarded")
        self._coordinator.release_handle(self.node_id, self.source_sha256)

    def discard_if_pending(self) -> None:
        latest = self.poll()
        if not latest.get("terminal"):
            self.cancel("deferred_candidate_aborted")
        self._coordinator.release_handle(self.node_id, self.source_sha256)


class PreflightV3Coordinator:
    """One shared coordinator per MLEvolve process backed by PreflightService(max_workers)."""

    def __init__(
        self,
        *,
        max_workers: int = 4,
        cpu_timeout_seconds: int = 300,
        reduced_workload: bool = True,
        service: PreflightService | None = None,
    ) -> None:
        self.max_workers = max(1, int(max_workers))
        self.cpu_timeout_seconds = min(300, max(1, int(cpu_timeout_seconds)))
        self.reduced_workload = bool(reduced_workload)
        self.service = service or PreflightService(max_workers=self.max_workers)
        self._lock = threading.Lock()
        self._handles: dict[tuple[str, str], V3PreflightHandle] = {}
        self._closed = False

    def submit_candidate(
        self,
        *,
        node_id: str,
        source_path: Path,
        code: str,
        task_name: str,
        data_dir: Path,
        run_wd: Path,
        target_gpu_name: str | None = None,
        target_software: dict[str, str | None] | None = None,
    ) -> V3PreflightHandle:
        key_node = str(node_id)
        safe = _safe_id(key_node)
        events_path = run_wd.resolve() / "preflight" / safe / "events.jsonl"
        source_sha = hashlib.sha256(source_path.read_bytes()).hexdigest()

        # Invalidate any earlier revision for the same node_id before checking this one.
        stale: list[V3PreflightHandle] = []
        with self._lock:
            if self._closed:
                raise RuntimeError("PreflightV3Coordinator is closed")
            existing = self._handles.get((key_node, source_sha))
            if existing is not None:
                return existing
            for (nid, sha), handle in list(self._handles.items()):
                if nid == key_node and sha != source_sha:
                    stale.append(handle)
                    self._handles.pop((nid, sha), None)
        for handle in stale:
            handle.cancel("source_revision_changed")

        manifest_path, meta = build_v3_manifest(
            source_path=source_path,
            code=code,
            node_id=key_node,
            task_name=task_name,
            data_dir=data_dir,
            run_wd=run_wd,
            target_gpu_name=target_gpu_name,
            cpu_timeout_seconds=self.cpu_timeout_seconds,
            reduced_workload=self.reduced_workload,
            target_software=target_software,
        )
        if manifest_path is None:
            blocked = {
                "checker_status": "BLOCK_INCONCLUSIVE",
                "raw_status": "BLOCK_INCONCLUSIVE",
                "admission_allowed": False,
                "validated": False,
                "provisional": False,
                "terminal": True,
                "request_id": None,
                "candidate_hash": f"sha256:{source_sha}",
                "manifest_hash": None,
                "diagnostics": [
                    {"code": "SUB001", "message": msg} for msg in meta.get("contract_issues", [])
                ],
                "report": None,
            }
            _append_jsonl(events_path, {"event_schema_version": 2, **blocked})
            return V3PreflightHandle(
                coordinator=self,
                node_id=key_node,
                source_sha256=source_sha,
                manifest_path=None,
                events_path=events_path,
                requires_gpu=True,
                submission=None,
                initial_decision=blocked,
            )

        submission = self.service.submit(manifest_path)
        initial_decision = classify_v3_update(submission.initial)
        _append_jsonl(events_path, submission.initial.to_dict())
        handle = V3PreflightHandle(
            coordinator=self,
            node_id=key_node,
            source_sha256=source_sha,
            manifest_path=manifest_path,
            events_path=events_path,
            requires_gpu=bool(meta.get("requires_gpu", True)),
            submission=submission,
            initial_decision=initial_decision,
        )
        with self._lock:
            if not self._closed:
                self._handles[(key_node, source_sha)] = handle
        return handle

    def release_handle(self, node_id: str, source_sha256: str) -> None:
        with self._lock:
            self._handles.pop((str(node_id), source_sha256), None)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            handles = list(self._handles.values())
            self._handles.clear()
        for handle in handles:
            handle.cancel("service_shutdown")
        self.service.close()
