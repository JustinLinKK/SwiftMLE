"""Prepared profiles reach v5.1.1 only while their source still matches."""

from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

from localml_scheduler.domain import PackingSpec, TrainingJob
from localml_scheduler.hardware import HardwareProfile
from localml_scheduler.scheduler.v511_production_profiles import V511ProductionProfiles, _source_closure

SOURCE = """\
class CandidateAdapter:
    def build_training_loader(self):
        return [1, 2, 3]

def main():
    train_loader = CandidateAdapter().build_training_loader()
    TRAIN_EPOCHS = 2
    STEPS_PER_EPOCH = len(train_loader)
    TOTAL_OPTIMIZER_UPDATES = TRAIN_EPOCHS * STEPS_PER_EPOCH
    for epoch in range(TRAIN_EPOCHS):
        for batch in train_loader:
            optimizer.step()
"""


class _Prepared:
    def __init__(self):
        self.enqueued = []
        self.ready_ids = set()
        self.failures = {}

    def enqueue(self, job, batch):
        self.enqueued.append((job.job_id, batch))

    def ready(self, job, batch):
        return (job.job_id, batch) in self.ready_ids

    def predict_profile_options(self, job, batches):
        return {batches[0]: {
            "v511_fingerprint": {"schema": "fifo_training_fingerprint_v1"},
            "batch_size": batches[0],
        }}

    def stop(self, timeout=3):
        return True


def _job(source: Path) -> TrainingJob:
    digest = sha256(source.read_bytes()).hexdigest()
    return TrainingJob.create(
        runner_target="builtins.print", baseline_model_id="candidate",
        baseline_model_path=str(source), packing=PackingSpec(eligible=True),
        metadata={"resolved_batch_size": 2, "runtime_steps_per_epoch": 3,
                  "runtime_planned_epochs": 2, "runtime_total_optimizer_updates": 6,
                  "v511_declared_source_sha256": digest,
                  "v511_cpu_loader_receipt": {
                      "schema": "v511_cpu_loader_length_v1",
                      "source_sha256": digest, "steps_per_epoch": 3}},
    )


def test_preparation_never_predicts_on_dispatch_thread_and_rejects_changed_source(tmp_path):
    (tmp_path / "localml_scheduler").mkdir()
    (tmp_path / "localml_scheduler" / "a.py").write_text("pass\n")
    (tmp_path / "Agent" / "MLEvolve").mkdir(parents=True)
    (tmp_path / "Agent" / "MLEvolve" / "b.py").write_text("pass\n")
    source = tmp_path / "candidate.py"
    source.write_text(SOURCE)
    prepared = _Prepared()
    predictor = SimpleNamespace(available=True, _released=object())
    hardware = HardwareProfile("host", "linux", "NVIDIA A10G", 23000,
                               "8.6", "12.8", "2.9")
    service = V511ProductionProfiles(predictor, hardware, project_root=tmp_path,
                                     backend="cuda_process", gpu_uuid="GPU-fixture",
                                     prepared=prepared)
    job = _job(source)
    assert service.observe([job]) == {}
    assert prepared.enqueued == [(job.job_id, 2)]
    prepared.ready_ids.add((job.job_id, 2))
    profile = service.observe([job])[job.job_id]
    assert profile["batch_size"] == 2
    assert profile["v511_source_sha256"] == sha256(source.read_bytes()).hexdigest()
    source.write_text("print('changed')\n")
    assert service.observe([job]) == {}
    assert service.stop()


def test_source_closure_accepts_project_below_cache_but_skips_nested_cache(tmp_path):
    project = tmp_path / ".cache" / "paired_source"
    scheduler = project / "localml_scheduler"
    agent = project / "Agent" / "MLEvolve"
    scheduler.mkdir(parents=True)
    agent.mkdir(parents=True)
    (scheduler / "worker.py").write_text("pass\n")
    (agent / "run.py").write_text("pass\n")
    nested_cache = agent / ".cache"
    nested_cache.mkdir()
    (nested_cache / "stale.py").write_text("raise RuntimeError\n")
    closure = _source_closure(project)
    assert set(closure) == {"localml_scheduler/worker.py", "Agent/MLEvolve/run.py"}
