"""Source and process boundaries for opt-in generated training receipts."""

import os
from pathlib import Path
import subprocess
import sys
from textwrap import indent

import pytest

from localml_scheduler.adapters.v511_fixed_training_plan import extract_fixed_training_plan
from localml_scheduler.adapters.v511_training_receipts import read_training_receipts
from localml_scheduler.domain import TrainingJob
from localml_scheduler.execution.candidate_container import CandidateContainerPolicy
from localml_scheduler.scheduler.v511_training_evidence import (
    TrainingEvidenceMismatch, source_bound_training_snapshot,
)


SOURCE = """import torch
from torch.utils.data import DataLoader, TensorDataset
TRAIN_EPOCHS = 1
train_loader = DataLoader(TensorDataset(torch.ones(4, 2)), batch_size=2)
STEPS_PER_EPOCH = len(train_loader)
TOTAL_OPTIMIZER_UPDATES = TRAIN_EPOCHS * STEPS_PER_EPOCH
model = torch.nn.Linear(2, 1)
optimizer = torch.optim.AdamW(model.parameters())
for epoch in range(TRAIN_EPOCHS):
    for batch in train_loader:
        optimizer.zero_grad()
        model(batch[0]).sum().backward()
        optimizer.step()
"""
GUARDED_SOURCE = "if __name__ == '__main__':\n" + indent(SOURCE, "    ")


def test_candidate_receipt_parent_can_be_created_by_isolated_hook(tmp_path):
    if os.getgid() != 1000:
        pytest.skip("candidate workspace contract requires group 1000")
    project = tmp_path / "project"
    run_root = project / ".cache" / "runs" / "stamp"
    workspace = run_root / "candidate"
    model_cache = project / ".cache" / "candidate_model_cache" / "stamp"
    dataset = tmp_path / "public"
    hook = project / "localml_scheduler" / "execution" / "v511_sitecustomize" / "sitecustomize.py"
    for directory in (workspace, model_cache, dataset, hook.parent):
        directory.mkdir(parents=True, exist_ok=True)
    workspace.chmod(0o2770)
    model_cache.chmod(0o2770)
    hook.write_text("# trusted measurement hook\n")
    source = workspace / "runfile.py"
    source.write_text(SOURCE)
    policy = CandidateContainerPolicy(
        image="sha256:" + "b" * 64, project_root=project, run_root=run_root,
        dataset_root=dataset, dataset_name="petfinder-pawpularity-score",
        gpu_device="0", memory_limit="3584m", model_cache_root=model_cache,
        enable_v511_training_receipts=True,
    )
    command = policy.docker_command("a" * 32, source)
    assert any("LIGHTNING_V511_EVIDENCE_RECEIPT=" in value for value in command)
    assert not (workspace / "working").exists()

    (workspace / "working").symlink_to(dataset, target_is_directory=True)
    with pytest.raises(ValueError, match="receipt output"):
        policy.docker_command("a" * 32, source)
    (workspace / "working").unlink()
    (workspace / "working").mkdir()
    (workspace / "working" / "v511_training_receipts.jsonl").write_text("old")
    with pytest.raises(ValueError, match="receipt output"):
        policy.docker_command("a" * 32, source)


def test_exact_budget_gate_rejects_early_exit_and_conditional_update():
    plan = extract_fixed_training_plan(SOURCE)
    assert plan is not None and plan.epochs == 1
    clock_exit = SOURCE.replace("optimizer.step()", "if time.time() > limit:\n            break\n        optimizer.step()")
    conditional = SOURCE.replace("optimizer.step()", "if ready:\n            optimizer.step()")
    assert extract_fixed_training_plan(clock_exit) is None
    assert extract_fixed_training_plan(conditional) is None


def test_direct_learning_rate_step_preserves_one_optimizer_update_per_batch():
    source = SOURCE.replace(
        "for epoch in range(TRAIN_EPOCHS):",
        "scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=2)\n"
        "for epoch in range(TRAIN_EPOCHS):",
    ).replace("        optimizer.step()", "        optimizer.step()\n        scheduler.step()")
    assert extract_fixed_training_plan(source) is not None
    assert extract_fixed_training_plan(source.replace(
        "scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=2)",
        "scheduler = optimizer",
    )) is None
    assert extract_fixed_training_plan(source.replace(
        "        scheduler.step()", "        optimizer.step()\n        scheduler.step()",
    )) is None
    assert extract_fixed_training_plan(source.replace(
        "        optimizer.step()\n        scheduler.step()",
        "        scheduler.step()\n        optimizer.step()",
    )) is None


def test_main_guarded_generated_training_is_accepted_without_import_execution():
    plan = extract_fixed_training_plan(GUARDED_SOURCE)
    assert plan is not None and plan.epochs == 1
    assert extract_fixed_training_plan(
        GUARDED_SOURCE.replace("__main__", "other_entry"),
    ) is None


def test_immutable_module_epoch_constant_is_accepted_but_reassignment_abstains():
    source = "TRAIN_EPOCHS = 2\n\ndef main():\n" + indent(
        SOURCE.replace("TRAIN_EPOCHS = 1\n", ""), "    ",
    )
    plan = extract_fixed_training_plan(source)
    assert plan is not None and plan.epochs == 2
    assert extract_fixed_training_plan(source.replace(
        "def main():", "TRAIN_EPOCHS = 3\n\ndef main():",
    )) is None
    assert extract_fixed_training_plan(source.replace(
        "TRAIN_EPOCHS = 2", "TRAIN_EPOCHS = get_epochs()",
    )) is None


@pytest.mark.parametrize("source_text", [SOURCE, GUARDED_SOURCE])
def test_isolated_python_hook_records_actual_updates_and_source_hash(tmp_path, source_text):
    source = tmp_path / "runfile.py"
    source.write_text(source_text)
    plan = extract_fixed_training_plan(source_text)
    assert plan is not None
    receipt = tmp_path / "receipt.jsonl"
    project = Path(__file__).resolve().parents[2]
    hook_dir = project / "localml_scheduler" / "execution" / "v511_sitecustomize"
    env = {
        **os.environ,
        "PYTHONPATH": f"{hook_dir}{os.pathsep}{project}",
        "PYTHONDONTWRITEBYTECODE": "1",
        "LIGHTNING_V511_EVIDENCE_SOURCE": str(source),
        "LIGHTNING_V511_EVIDENCE_RECEIPT": str(receipt),
        "LIGHTNING_V511_EVIDENCE_SHA256": plan.source_sha256,
    }
    result = subprocess.run([sys.executable, "-u", str(source)],
                            env=env, capture_output=True, text=True, timeout=20,
                            preexec_fn=lambda: os.umask(0o077))
    assert result.returncode == 0, result.stderr
    assert receipt.stat().st_mode & 0o777 == 0o640
    state = read_training_receipts(receipt, source_sha256=plan.source_sha256)
    assert (state.steps_per_epoch, state.successful_updates,
            state.total_optimizer_updates) == (2, 2, 2)
    assert (0 < state.started_monotonic_ns < state.first_update_monotonic_ns
            <= state.last_update_monotonic_ns <= state.last_receipt_monotonic_ns)
    job = TrainingJob.create(
        runner_target="example:run", baseline_model_id="candidate:one",
        baseline_model_path=str(source), max_epochs=1,
        metadata={"resolved_batch_size": 2,
                  "v511_declared_source_sha256": plan.source_sha256},
    )
    working = tmp_path / "working"
    working.mkdir()
    mounted_receipt = working / "v511_training_receipts.jsonl"
    mounted_receipt.write_bytes(receipt.read_bytes())
    snapshot = source_bound_training_snapshot(job)
    assert snapshot is not None
    assert (snapshot.metadata["runtime_global_step"],
            snapshot.metadata["runtime_steps_per_epoch"],
            snapshot.metadata["runtime_total_optimizer_updates"],
            snapshot.metadata["v51_phase"]) == (2, 2, 2, "finishing")
    job.metadata["v511_cpu_loader_receipt"] = {
        "schema": "v511_cpu_loader_length_v1",
        "source_sha256": plan.source_sha256,
        "steps_per_epoch": 2,
    }
    job.metadata["runtime_steps_per_epoch"] = 2
    assert source_bound_training_snapshot(job) is not None
    job.metadata["v511_cpu_loader_receipt"]["steps_per_epoch"] = 3
    with pytest.raises(TrainingEvidenceMismatch):
        source_bound_training_snapshot(job)
    job.metadata["v511_cpu_loader_receipt"]["steps_per_epoch"] = 2
    assert "runtime_global_step" not in job.metadata
    lines = mounted_receipt.read_bytes().splitlines(keepends=True)
    mounted_receipt.write_bytes(b"".join(lines[:-1]))
    partial = source_bound_training_snapshot(job)
    assert partial is not None
    assert partial.metadata["runtime_global_step"] == 1
    assert partial.metadata["v51_phase"] == "training"
    source.write_text(SOURCE + "\n# changed after submission")
    assert source_bound_training_snapshot(job) is None
    with pytest.raises(ValueError, match="identity"):
        read_training_receipts(receipt, source_sha256="0" * 64)


def test_changed_source_fails_closed_before_valid_receipts(tmp_path):
    source = tmp_path / "runfile.py"
    plan = extract_fixed_training_plan(SOURCE)
    assert plan is not None
    source.write_text(SOURCE.replace("TRAIN_EPOCHS = 1", "TRAIN_EPOCHS = 2"))
    receipt = tmp_path / "receipt.jsonl"
    project = Path(__file__).resolve().parents[2]
    hook_dir = project / "localml_scheduler" / "execution" / "v511_sitecustomize"
    env = {
        **os.environ,
        "PYTHONPATH": f"{hook_dir}{os.pathsep}{project}",
        "PYTHONDONTWRITEBYTECODE": "1",
        "LIGHTNING_V511_EVIDENCE_SOURCE": str(source),
        "LIGHTNING_V511_EVIDENCE_RECEIPT": str(receipt),
        "LIGHTNING_V511_EVIDENCE_SHA256": plan.source_sha256,
    }
    subprocess.run([sys.executable, "-u", str(source)],
                   env=env, capture_output=True, text=True, timeout=20)
    with pytest.raises((ValueError, FileNotFoundError)):
        read_training_receipts(receipt, source_sha256=plan.source_sha256)


def test_live_partial_record_is_deferred_but_complete_corruption_fails(tmp_path):
    source = tmp_path / "runfile.py"
    source.write_text(SOURCE)
    plan = extract_fixed_training_plan(SOURCE)
    assert plan is not None
    receipt = tmp_path / "receipt.jsonl"
    project = Path(__file__).resolve().parents[2]
    hook_dir = project / "localml_scheduler" / "execution" / "v511_sitecustomize"
    env = {
        **os.environ,
        "PYTHONPATH": f"{hook_dir}{os.pathsep}{project}",
        "PYTHONDONTWRITEBYTECODE": "1",
        "LIGHTNING_V511_EVIDENCE_SOURCE": str(source),
        "LIGHTNING_V511_EVIDENCE_RECEIPT": str(receipt),
        "LIGHTNING_V511_EVIDENCE_SHA256": plan.source_sha256,
    }
    result = subprocess.run([sys.executable, "-u", str(source)], env=env,
                            capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
    expected = read_training_receipts(receipt, source_sha256=plan.source_sha256,
                                      source_path=source)
    with receipt.open("ab") as stream:
        stream.write(b'{"kind":"successful_update"')
    assert read_training_receipts(receipt, source_sha256=plan.source_sha256,
                                  source_path=source) == expected
    with pytest.raises(ValueError, match="incomplete terminal"):
        read_training_receipts(receipt, source_sha256=plan.source_sha256,
                               source_path=source, require_complete=True)
    with receipt.open("ab") as stream:
        stream.write(b"\n")
    with pytest.raises(ValueError):
        read_training_receipts(receipt, source_sha256=plan.source_sha256,
                               source_path=source)
    source.write_text(SOURCE + "\n# changed")
    with pytest.raises(ValueError, match="candidate source differs"):
        read_training_receipts(receipt, source_sha256=plan.source_sha256,
                               source_path=source)
