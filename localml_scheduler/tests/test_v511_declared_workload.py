"""Explicit generated-code predictor contract stays source-bound and opt-in."""

from textwrap import indent

from localml_scheduler.adapters.v511_declared_workload import declared_workload_metadata
from localml_scheduler.adapters.mlevolve import build_mlevolve_job
from localml_scheduler.domain import BatchResolution
from localml_scheduler.prediction.job_contract import prediction_metadata


SOURCE = '''import torch
from torch.utils.data import DataLoader, TensorDataset
BATCH_TRAIN = 2
V511_WORKLOAD_CONTRACT = {
    "version": "mlevolve.perfseer_workload.v1",
    "mode": "candidate_adapter",
    "entry": "CandidateAdapter",
    "adapter": {
        "context": {}, "scenario": {},
        "batch_spec": {
            "image": {"shape": ["$batch", 3, 2, 2], "dtype": "float32"},
            "target": {"shape": ["$batch", 1], "dtype": "float32"},
        },
    },
    "loss": {"kind": "candidate_adapter_training_step"},
    "training": {
        "precision": "fp32_ieee", "gradient_accumulation_steps": 1,
        "optimizer": {"name": "adamw", "lr": 0.001, "weight_decay": 0.0001,
                      "foreach": None, "fused": None},
        "scheduler": {"name": "none"}, "backend": "pytorch",
    },
}
class CandidateAdapter:
    pass
TRAIN_EPOCHS = 2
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
'''


def test_literal_fixed_plan_contract_is_available_without_running_source(tmp_path):
    path = tmp_path / "candidate.py"
    path.write_text(SOURCE)
    metadata = declared_workload_metadata(path)
    assert metadata is not None
    assert metadata["resolved_batch_size"] == 2
    assert len(metadata["v511_declared_source_sha256"]) == 64
    assert metadata["runtime_planned_epochs"] == 2
    assert metadata["perfseer_model"]["source_path"] == str(path)
    assert metadata["perfseer_model"]["workload_contract"]["mode"] == "candidate_adapter"
    job = build_mlevolve_job(
        workflow_id="paired-petfinder", baseline_model_id="candidate:one",
        baseline_model_path=str(path), runner_target="example:run",
        metadata=metadata, max_epochs=metadata["runtime_planned_epochs"],
    )
    assert BatchResolution.resolved_batch_size(job) == 2
    assert job.max_epochs == 2
    assert prediction_metadata(job)["workload_contract"]["entry"] == "CandidateAdapter"


def test_main_guarded_training_keeps_the_declared_predictor_contract(tmp_path):
    prefix, training = SOURCE.split("TRAIN_EPOCHS = 2\n", 1)
    guarded = prefix + "if __name__ == '__main__':\n" + indent(
        "TRAIN_EPOCHS = 2\n" + training, "    ",
    )
    path = tmp_path / "candidate.py"
    path.write_text(guarded)
    metadata = declared_workload_metadata(path)
    assert metadata is not None
    assert metadata["runtime_planned_epochs"] == 2


def test_missing_or_changed_contract_abstains(tmp_path):
    path = tmp_path / "candidate.py"
    for source in (
        SOURCE.replace("V511_WORKLOAD_CONTRACT = {", "OTHER_CONTRACT = {"),
        SOURCE.replace('"precision": "fp32_ieee"', '"precision": "fp16_amp"'),
        SOURCE.replace("BATCH_TRAIN = 2", "BATCH_TRAIN = unknown_batch"),
        SOURCE.replace("optimizer.step()", "if ready:\n            optimizer.step()"),
        SOURCE.replace("class CandidateAdapter:", "class DifferentAdapter:"),
    ):
        path.write_text(source)
        assert declared_workload_metadata(path) is None
