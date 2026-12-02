"""Unsupported generated code must never be counted as paired GPU work."""

from __future__ import annotations

from engine.executor import Interpreter
from utils.paired_training_gate import missing_paired_evidence


def test_missing_contract_is_rejected_before_executor_setup(monkeypatch) -> None:
    monkeypatch.setenv("LIGHTNING_V511_PAIRED_TRAINING_EVIDENCE", "1")
    code = "import torch\nprint('Final Validation Score: 25')\n"
    missing = missing_paired_evidence(code)
    assert "one top-level CandidateAdapter" in missing
    assert "literal V511_WORKLOAD_CONTRACT" in missing
    interpreter = Interpreter.__new__(Interpreter)
    result = interpreter.run(code, "unsupported")
    assert result.exc_type == "PreflightRejected"
    assert result.exec_time == 0.0
    assert result.exc_info["scheduler_started"] is False


def test_literal_source_structure_passes_shared_gate() -> None:
    code = '''
BATCH_TRAIN = 2
V511_WORKLOAD_CONTRACT = {
    "version": "mlevolve.perfseer_workload.v1", "mode": "candidate_adapter",
    "entry": "CandidateAdapter",
}
class CandidateAdapter:
    def build_model(self, context): pass
    def build_optimizer(self, model, context): pass
    def build_train_batch(self, scenario, device): pass
    def build_validation_batch(self, scenario, device): pass
    def training_step(self, model, batch, context): pass
    def validation_step(self, model, batch, context): pass
    def build_training_loader(self): pass
def main():
    TRAIN_EPOCHS = 1
    train_loader = CandidateAdapter().build_training_loader()
    STEPS_PER_EPOCH = len(train_loader)
    TOTAL_OPTIMIZER_UPDATES = TRAIN_EPOCHS * STEPS_PER_EPOCH
'''
    assert missing_paired_evidence(code) == ()
    # This only proves source structure. The scheduler's stronger contract,
    # CPU loader, optimizer and actual update receipts remain mandatory.


def test_nonliteral_contract_fails_closed() -> None:
    code = '''
BATCH_TRAIN = 2
V511_WORKLOAD_CONTRACT = make_contract()
class CandidateAdapter:
    def build_model(self, context): pass
    def build_optimizer(self, model, context): pass
    def build_train_batch(self, scenario, device): pass
    def build_validation_batch(self, scenario, device): pass
    def training_step(self, model, batch, context): pass
    def validation_step(self, model, batch, context): pass
    def build_training_loader(self): pass
TRAIN_EPOCHS = 1
STEPS_PER_EPOCH = 2
TOTAL_OPTIMIZER_UPDATES = 2
'''
    assert "literal V511_WORKLOAD_CONTRACT" in missing_paired_evidence(code)


def test_device_dependent_epochs_fail_closed() -> None:
    code = '''
BATCH_TRAIN = 2
V511_WORKLOAD_CONTRACT = {
    "version": "mlevolve.perfseer_workload.v1", "mode": "candidate_adapter",
    "entry": "CandidateAdapter",
}
class CandidateAdapter:
    def build_model(self, context): pass
    def build_optimizer(self, model, context): pass
    def build_train_batch(self, scenario, device): pass
    def build_validation_batch(self, scenario, device): pass
    def training_step(self, model, batch, context): pass
    def validation_step(self, model, batch, context): pass
    def build_training_loader(self): pass
def main():
    TRAIN_EPOCHS = 5 if torch.cuda.is_available() else 1
    train_loader = CandidateAdapter().build_training_loader()
    STEPS_PER_EPOCH = len(train_loader)
    TOTAL_OPTIMIZER_UPDATES = TRAIN_EPOCHS * STEPS_PER_EPOCH
'''
    assert "one literal positive TRAIN_EPOCHS" in missing_paired_evidence(code)


def test_pretrained_download_fails_closed() -> None:
    source = '''
BATCH_TRAIN = 2
V511_WORKLOAD_CONTRACT = {
    "version": "mlevolve.perfseer_workload.v1", "mode": "candidate_adapter",
    "entry": "CandidateAdapter",
}
class CandidateAdapter:
    def build_model(self, context):
        return models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    def build_optimizer(self, model, context): pass
    def build_train_batch(self, scenario, device): pass
    def build_validation_batch(self, scenario, device): pass
    def training_step(self, model, batch, context): pass
    def validation_step(self, model, batch, context): pass
    def build_training_loader(self): pass
def main():
    TRAIN_EPOCHS = 2
    train_loader = CandidateAdapter().build_training_loader()
    STEPS_PER_EPOCH = len(train_loader)
    TOTAL_OPTIMIZER_UPDATES = TRAIN_EPOCHS * STEPS_PER_EPOCH
'''
    assert "offline model construction without pretrained download" in missing_paired_evidence(source)
