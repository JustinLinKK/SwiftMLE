"""Task-scoped soft runtime estimates from pretrained backbone work scores."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

from .script_introspection import (
    FOLD_PARAM_NAMES,
    detect_epoch_count,
    detect_fold_count,
    detect_training_repeat_count,
)


@dataclass(frozen=True)
class CandidateRuntimeEstimate:
    total_seconds: float
    training_epochs: int
    work_score_ms: float


class CandidateRuntimeCalibrator:
    """Apply a historical task/device calibration only to its pinned student."""

    def __init__(
        self,
        path: Path,
        *,
        task_key: str,
        hardware_key: str,
        pretrained_artifact: Path,
        agent_key: str | None = None,
    ) -> None:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("task_key") != task_key:
            raise ValueError("PerfSeer runtime calibration task does not match")
        if payload.get("hardware_key") != hardware_key:
            raise ValueError("PerfSeer runtime calibration hardware does not match")
        if agent_key is not None and payload.get("agent_key") != agent_key:
            raise ValueError("PerfSeer runtime calibration agent does not match")
        actual_sha256 = hashlib.sha256(Path(pretrained_artifact).read_bytes()).hexdigest()
        if payload.get("pretrained_artifact_sha256") != actual_sha256:
            raise ValueError("PerfSeer runtime calibration artifact does not match")
        sample_size = int(payload.get("sample_size") or 0)
        if sample_size < 9:
            raise ValueError("PerfSeer runtime calibration needs at least nine completed examples")
        self.seconds_per_predicted_ms_work = float(
            payload.get("seconds_per_predicted_ms_work") or 0.0
        )
        if not math.isfinite(self.seconds_per_predicted_ms_work) or self.seconds_per_predicted_ms_work <= 0:
            raise ValueError("PerfSeer runtime calibration scale must be positive and finite")

    @staticmethod
    def _executed_folds(code: str) -> int:
        """Count declared folds only when training occurs inside their loop."""
        declared = detect_fold_count(code)
        if not declared or declared < 2:
            return 1
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return 1
        fold_assignments: dict[str, list[int]] = {}
        for statement in ast.walk(tree):
            if not isinstance(statement, ast.Assign):
                continue
            for target in statement.targets:
                if isinstance(target, ast.Name) and target.id in FOLD_PARAM_NAMES:
                    fold_assignments.setdefault(target.id, []).append(
                        statement.value.value
                        if isinstance(statement.value, ast.Constant)
                        and type(statement.value.value) is int else -1
                    )
        for loop in ast.walk(tree):
            if not isinstance(loop, ast.For):
                continue
            target_names = {
                node.id.lower() for node in ast.walk(loop.target) if isinstance(node, ast.Name)
            }
            named_fold = any("fold" in name for name in target_names)
            counted_fold_range = (
                isinstance(loop.iter, ast.Call)
                and isinstance(loop.iter.func, ast.Name)
                and loop.iter.func.id == "range"
                and len(loop.iter.args) == 1
                and not loop.iter.keywords
                and isinstance(loop.iter.args[0], ast.Name)
                and fold_assignments.get(loop.iter.args[0].id) == [declared]
            )
            if not named_fold and not counted_fold_range:
                continue
            for statement in loop.body:
                for node in ast.walk(statement):
                    if isinstance(node, ast.For) and any(
                        isinstance(part, ast.Name) and "epoch" in part.id.lower()
                        for part in ast.walk(node.iter)
                    ):
                        return declared
                    if isinstance(node, ast.Call):
                        name = node.func.id if isinstance(node.func, ast.Name) else (
                            node.func.attr if isinstance(node.func, ast.Attribute) else ""
                        )
                        if name.lower().startswith("train_") or name.lower() in {"fit", "train"}:
                            return declared
        return 1

    @staticmethod
    def _has_multiple_epoch_loops(code: str) -> bool:
        """One backbone score cannot time separate training loops unambiguously."""
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return False
        count = 0
        for loop in ast.walk(tree):
            if not isinstance(loop, ast.For):
                continue
            if any(
                isinstance(target, ast.Name)
                and (target.id.lower() == "ep" or "epoch" in target.id.lower())
                for target in ast.walk(loop.target)
            ):
                count += 1
                if count > 1:
                    return True
        return False

    @staticmethod
    def _has_wall_clock_training_limit(code: str) -> bool:
        """Decline static work counts when a literal clock budget can break a loop."""
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return False
        if not any(
            isinstance(statement, ast.Import)
            and any(alias.name == "time" and alias.asname is None for alias in statement.names)
            for statement in tree.body
        ):
            return False

        def positive_literal(node: ast.AST) -> bool:
            if isinstance(node, ast.Constant):
                return type(node.value) in {int, float} and node.value > 0
            if isinstance(node, ast.IfExp):
                return positive_literal(node.body) and positive_literal(node.orelse)
            return (
                isinstance(node, ast.BinOp)
                and isinstance(node.op, ast.Mult)
                and positive_literal(node.left)
                and positive_literal(node.right)
            )

        literal_limits = {
            target.id
            for statement in ast.walk(tree)
            if isinstance(statement, ast.Assign)
            and positive_literal(statement.value)
            for target in statement.targets if isinstance(target, ast.Name)
        }

        def clock_call(node: ast.AST) -> bool:
            return (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "time"
                and node.func.attr == "time"
                and not node.args and not node.keywords
            )

        if not any(clock_call(node) for node in ast.walk(tree)):
            return False
        clock_aliases = {
            target.id
            for statement in ast.walk(tree)
            if isinstance(statement, ast.Assign) and clock_call(statement.value)
            for target in statement.targets if isinstance(target, ast.Name)
        }
        clock_aliases.update(
            target.id
            for statement in ast.walk(tree)
            if isinstance(statement, ast.Assign)
            and isinstance(statement.value, ast.BinOp)
            and isinstance(statement.value.op, ast.Sub)
            and clock_call(statement.value.left)
            and isinstance(statement.value.right, ast.Name)
            and statement.value.right.id in clock_aliases
            for target in statement.targets if isinstance(target, ast.Name)
        )

        def clock_value(node: ast.AST) -> bool:
            return clock_call(node) or (
                isinstance(node, ast.Name) and node.id in clock_aliases
            )

        deadlines = {
            target.id
            for statement in ast.walk(tree)
            if isinstance(statement, ast.Assign)
            and isinstance(statement.value, ast.BinOp)
            and isinstance(statement.value.op, ast.Add)
            and (
                (clock_value(statement.value.left)
                 and (positive_literal(statement.value.right)
                      or (isinstance(statement.value.right, ast.Name)
                          and statement.value.right.id in literal_limits)))
                or (clock_value(statement.value.right)
                    and (positive_literal(statement.value.left)
                         or (isinstance(statement.value.left, ast.Name)
                             and statement.value.left.id in literal_limits)))
            )
            for target in statement.targets if isinstance(target, ast.Name)
        }
        return any(
            isinstance(loop, (ast.For, ast.While))
            and any(
                isinstance(statement, ast.If)
                and any(
                    clock_call(part)
                    or (isinstance(part, ast.Name) and part.id in clock_aliases)
                    for part in ast.walk(statement.test)
                )
                and any(
                    isinstance(part, ast.Name)
                    and part.id in literal_limits | deadlines
                    for part in ast.walk(statement.test)
                )
                and any(isinstance(part, ast.Break) for child in statement.body
                        for part in ast.walk(child))
                for statement in ast.walk(loop)
            )
            for loop in ast.walk(tree)
        )

    @staticmethod
    def _explicit_gpu_epoch_budget(code: str) -> int | None:
        """Resolve only the complete, literal CUDA-device/epoch chain."""
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return None
        if not any(
            isinstance(statement, ast.Import)
            and any(alias.name == "torch" and alias.asname is None for alias in statement.names)
            for statement in tree.body
        ) or any(
            isinstance(node, ast.Name)
            and node.id == "torch"
            and isinstance(node.ctx, (ast.Store, ast.Del))
            for node in ast.walk(tree)
        ):
            return None
        budgets: set[int] = set()
        for function in tree.body:
            if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if not any(
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Name)
                and call.func.id == function.name
                for statement in tree.body if statement is not function
                for call in ast.walk(statement)
            ):
                continue
            device_name: str | None = None
            cuda_name: str | None = None
            for statement in function.body:
                if not isinstance(statement, ast.Assign) or len(statement.targets) != 1:
                    continue
                target = statement.targets[0]
                if not isinstance(target, ast.Name):
                    continue
                value = statement.value
                if (
                    isinstance(value, ast.Call)
                    and isinstance(value.func, ast.Attribute)
                    and isinstance(value.func.value, ast.Name)
                    and value.func.value.id == "torch"
                    and value.func.attr == "device"
                    and len(value.args) == 1 and not value.keywords
                    and isinstance(value.args[0], ast.IfExp)
                    and ast.unparse(value.args[0].test) == "torch.cuda.is_available()"
                    and isinstance(value.args[0].body, ast.Constant)
                    and value.args[0].body.value == "cuda"
                    and isinstance(value.args[0].orelse, ast.Constant)
                    and value.args[0].orelse.value == "cpu"
                ):
                    device_name = target.id
                elif (
                    device_name is not None
                    and isinstance(value, ast.Compare)
                    and isinstance(value.left, ast.Attribute)
                    and isinstance(value.left.value, ast.Name)
                    and value.left.value.id == device_name
                    and value.left.attr == "type"
                    and len(value.ops) == len(value.comparators) == 1
                    and isinstance(value.ops[0], ast.Eq)
                    and isinstance(value.comparators[0], ast.Constant)
                    and value.comparators[0].value == "cuda"
                ):
                    cuda_name = target.id
                elif (
                    cuda_name is not None
                    and target.id == "total_epochs"
                    and isinstance(value, ast.IfExp)
                    and isinstance(value.test, ast.Name)
                    and value.test.id == cuda_name
                    and isinstance(value.body, ast.Constant)
                    and type(value.body.value) is int
                    and 0 < value.body.value <= 1000
                    and isinstance(value.orelse, ast.Constant)
                    and type(value.orelse.value) is int
                    and 0 < value.orelse.value <= 1000
                    and any(
                        isinstance(loop, ast.For)
                        and isinstance(loop.iter, ast.Call)
                        and isinstance(loop.iter.func, ast.Name)
                        and loop.iter.func.id == "range"
                        and len(loop.iter.args) == 1
                        and isinstance(loop.iter.args[0], ast.Name)
                        and loop.iter.args[0].id == target.id
                        for loop in function.body
                    )
                ):
                    budgets.add(value.body.value)
        return next(iter(budgets)) if len(budgets) == 1 else None

    def estimate(self, code: str, prediction: dict[str, float]) -> CandidateRuntimeEstimate | None:
        if self._has_wall_clock_training_limit(code) or self._has_multiple_epoch_loops(code):
            return None
        epochs = detect_epoch_count(code) or self._explicit_gpu_epoch_budget(code)
        if epochs is None or epochs <= 0:
            return None
        try:
            train_time_ms = float(prediction.get("train_time") or 0.0)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(train_time_ms) or train_time_ms <= 0:
            return None
        folds = self._executed_folds(code)
        repeats = detect_training_repeat_count(code) or 1
        training_epochs = int(epochs) * int(folds) * int(repeats)
        work_score_ms = train_time_ms * training_epochs
        total_seconds = work_score_ms * self.seconds_per_predicted_ms_work
        if not math.isfinite(total_seconds) or total_seconds <= 0:
            return None
        return CandidateRuntimeEstimate(
            total_seconds=total_seconds,
            training_epochs=training_epochs,
            work_score_ms=work_score_ms,
        )
