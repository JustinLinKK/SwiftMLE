"""Runtime update receipts for source-constrained generated PyTorch scripts.

This is an opt-in measurement hook, not a predictor or scheduler decision.
Only a matching source plan plus observed loader length and optimizer post-hooks
can supply step counts. A separate supervisor must still check memory and graph
evidence before v5.1.1 may change its admission limit.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time

from .v511_fixed_training_plan import FixedTrainingPlan, extract_fixed_training_plan


@dataclass(frozen=True, slots=True)
class TrainingReceiptState:
    source_sha256: str
    pid: int
    epochs: int
    steps_per_epoch: int | None
    successful_updates: int
    total_optimizer_updates: int | None
    started_monotonic_ns: int
    first_update_monotonic_ns: int | None
    last_update_monotonic_ns: int | None
    last_receipt_monotonic_ns: int


class TrainingReceiptRecorder:
    """Observe actual optimizer post-hooks in the generated script process."""

    def __init__(self, source_path: Path, receipt_path: Path):
        self.source_path = Path(source_path).resolve(strict=True)
        source = self.source_path.read_text(encoding="utf-8")
        plan = extract_fixed_training_plan(source)
        if plan is None:
            raise ValueError("generated source has no strict fixed-update plan")
        self.plan: FixedTrainingPlan = plan
        self.receipt_path = Path(receipt_path)
        self._fd: int | None = None
        self._length: int | None = None
        self._updates = 0
        self._original_loader_len = None
        self._original_optimizer_init = None
        self._loader_type = None
        self._optimizer_type = None
        self._hook_handles = []

    def _frame(self, line: int | None = None):
        frame = sys._getframe(2)
        while frame is not None:
            if (Path(frame.f_code.co_filename).resolve() == self.source_path
                    and (line is None or frame.f_lineno == line)):
                return frame
            frame = frame.f_back
        return None

    def _write(self, kind: str, **values: object) -> None:
        if self._fd is None:
            raise RuntimeError("training receipt recorder is closed")
        payload = {"kind": kind, "source_sha256": self.plan.source_sha256,
                   "pid": os.getpid(), "monotonic_ns": time.monotonic_ns(), **values}
        line = (json.dumps(payload, sort_keys=True, allow_nan=False) + "\n").encode()
        if os.write(self._fd, line) != len(line):
            raise OSError("incomplete training receipt write")

    def install(self) -> "TrainingReceiptRecorder":
        from torch.optim import Optimizer
        from torch.utils.data import DataLoader

        if self._fd is not None:
            raise RuntimeError("training receipt recorder already installed")
        self.receipt_path.parent.mkdir(parents=True, exist_ok=True)
        # Candidate uid 1001 writes; controller uid 1000 shares gid 1000 and
        # must read live receipts without granting other candidates write access.
        self._fd = os.open(self.receipt_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_APPEND, 0o640)
        os.fchmod(self._fd, 0o640)
        self._loader_type, self._optimizer_type = DataLoader, Optimizer
        self._original_loader_len, self._original_optimizer_init = DataLoader.__len__, Optimizer.__init__
        recorder = self

        def observed_len(loader):
            length = recorder._original_loader_len(loader)
            frame = recorder._frame(recorder.plan.steps_line)
            if frame is not None and (frame.f_locals.get(recorder.plan.loader_name,
                                                          frame.f_globals.get(recorder.plan.loader_name)) is loader):
                if type(length) is not int or length <= 0 or (recorder._length is not None and recorder._length != length):
                    recorder._write("violation", reason="inconsistent_loader_length")
                else:
                    recorder._length = length
                    recorder._write("loader_length", steps_per_epoch=length,
                                    total_optimizer_updates=recorder.plan.epochs * length)
            return length

        def observed_optimizer_init(optimizer, *args, **kwargs):
            recorder._original_optimizer_init(optimizer, *args, **kwargs)
            if getattr(optimizer, "_v511_training_receipt_hook", False):
                return
            optimizer._v511_training_receipt_hook = True

            def after_step(actual_optimizer, _args, _kwargs):
                frame = recorder._frame(recorder.plan.step_line)
                if frame is None:
                    if recorder._frame() is not None:
                        recorder._write("violation", reason="optimizer_step_outside_declared_line")
                    return
                named = frame.f_locals.get(recorder.plan.optimizer_name,
                                           frame.f_globals.get(recorder.plan.optimizer_name))
                if named is not actual_optimizer or recorder._length is None:
                    recorder._write("violation", reason="optimizer_identity_or_budget_missing")
                    return
                recorder._updates += 1
                if recorder._updates > recorder.plan.epochs * recorder._length:
                    recorder._write("violation", reason="optimizer_updates_exceed_budget")
                    return
                recorder._write("successful_update", global_step=recorder._updates)

            recorder._hook_handles.append(optimizer.register_step_post_hook(after_step))

        DataLoader.__len__ = observed_len
        Optimizer.__init__ = observed_optimizer_init
        self._write("start", plan=asdict(self.plan))
        return self

    def close(self) -> None:
        for handle in self._hook_handles:
            handle.remove()
        self._hook_handles.clear()
        if self._loader_type is not None and self._original_loader_len is not None:
            self._loader_type.__len__ = self._original_loader_len
        if self._optimizer_type is not None and self._original_optimizer_init is not None:
            self._optimizer_type.__init__ = self._original_optimizer_init
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None

    def __enter__(self) -> "TrainingReceiptRecorder":
        return self.install()

    def __exit__(self, _type, _value, _traceback) -> None:
        self.close()


def read_training_receipts(
    path: Path, *, source_sha256: str, source_path: Path | None = None,
    require_complete: bool = False,
) -> TrainingReceiptState:
    """Validate records; defer a live final line or reject it after exit."""
    if source_path is not None and sha256(Path(source_path).read_bytes()).hexdigest() != source_sha256:
        raise ValueError("candidate source differs from training receipts")
    content = Path(path).read_bytes()
    if require_complete and content and not content.endswith(b"\n"):
        raise ValueError("incomplete terminal training receipt")
    # A live writer appends one line with a single write. A concurrent reader
    # may observe a prefix of that final write; it is not a durable record yet.
    complete = content.rsplit(b"\n", 1)[0] if b"\n" in content else b""
    rows = [json.loads(line) for line in complete.split(b"\n") if line]
    if not rows or rows[0].get("kind") != "start":
        raise ValueError("missing training receipt start")
    pid = rows[0].get("pid")
    plan = rows[0].get("plan")
    if (type(pid) is not int or pid <= 0 or not isinstance(plan, dict)
            or plan.get("source_sha256") != source_sha256
            or type(plan.get("epochs")) is not int or plan["epochs"] <= 0):
        raise ValueError("invalid training receipt identity")
    length = None
    updates = 0
    previous_ns = 0
    first_update_ns = None
    last_update_ns = None
    for row in rows:
        if (row.get("source_sha256") != source_sha256 or row.get("pid") != pid
                or type(row.get("monotonic_ns")) is not int
                or row["monotonic_ns"] < previous_ns):
            raise ValueError("mixed or nonmonotone training receipts")
        previous_ns = row["monotonic_ns"]
        kind = row.get("kind")
        if kind == "start":
            if row is not rows[0]:
                raise ValueError("duplicate training receipt start")
        elif kind == "loader_length":
            value = row.get("steps_per_epoch")
            if (type(value) is not int or value <= 0
                    or row.get("total_optimizer_updates") != plan["epochs"] * value
                    or (length is not None and length != value)):
                raise ValueError("invalid loader length receipt")
            length = value
        elif kind == "successful_update":
            if length is None or row.get("global_step") != updates + 1:
                raise ValueError("missing or nonmonotone optimizer update")
            updates += 1
            if updates > plan["epochs"] * length:
                raise ValueError("optimizer updates exceed plan")
            if first_update_ns is None:
                first_update_ns = row["monotonic_ns"]
            last_update_ns = row["monotonic_ns"]
        else:
            raise ValueError("unsupported or violated training receipt")
    return TrainingReceiptState(source_sha256, pid, plan["epochs"], length,
                                updates, plan["epochs"] * length if length else None,
                                rows[0]["monotonic_ns"], first_update_ns,
                                last_update_ns, previous_ns)
