"""Completion calibration reaches only copied, source-compatible jobs."""

from hashlib import sha256
from datetime import datetime, timezone
from pathlib import Path
import time

from localml_scheduler.domain import PackingSpec, TrainingJob
from localml_scheduler.scheduler.adaptive_fifo import AdaptiveFIFOController
from localml_scheduler.scheduler.v511_phase_evidence import V511PhaseEvidence
from localml_scheduler.scheduler.v511_phase_envelope import bind_phase_observation


def _job(tmp_path, index):
    source_dir = tmp_path / "scheduler_sources" / f"node_{index}"
    source_dir.mkdir(parents=True)
    source = source_dir / "runfile.py"
    source.write_text(f"print({index})\n")
    result_dir = tmp_path / "scheduler_results"
    result_dir.mkdir(exist_ok=True)
    return TrainingJob.create(
        runner_target="builtins.print", baseline_model_id=f"node_{index}",
        baseline_model_path=str(source),
        runner_kwargs={"result_path": str(result_dir / f"result_node_{index}.json")},
        packing=PackingSpec(eligible=True),
        metadata={"node_id": f"node_{index}", "placement_backend": "cuda_process"},
    )


def _profile(job):
    digest = sha256(Path(job.baseline_model_path).read_bytes()).hexdigest()
    return {"batch_size": 32, "v511_fingerprint": {
        "schema": "fifo_training_fingerprint_v1", "exact": "shared-graph-recipe",
        "source_provenance": {"files": [{"sha256": digest}]},
    }}


def _sample(job):
    return {
        "schema": "v511_completion_phase_observation_v1",
        "role": "completed_same_source_observation", "job_id": job.job_id,
        "source_sha256": sha256(Path(job.baseline_model_path).read_bytes()).hexdigest(),
        "hardware_key": "a10g-host", "successful_updates": 100,
        "startup_seconds": 4., "finish_seconds": 2., "delivery_seconds": .5,
        "observed_at": datetime.now(timezone.utc).isoformat(),
    }


def test_three_matching_completions_decorate_copy_only(tmp_path):
    jobs = [_job(tmp_path, index) for index in range(4)]
    evidence = V511PhaseEvidence()
    for job in jobs[:3]:
        evidence.completed[job.job_id] = bind_phase_observation(
            _sample(job), _profile(job), backend="cuda_process")
    target = jobs[3]
    copied = evidence.decorate([target], {target.job_id: _profile(target)},
                               hardware_key="a10g-host", backend="cuda_process")[0]
    assert copied.metadata["feedback_phase_model"]["model_role"] == "three_source_same_graph_empirical_envelope_proxy"
    assert copied.metadata["v51_backend"] == "cuda_process"
    assert "feedback_phase_model" not in target.metadata
    assert "v51_backend" not in target.metadata
    assert "feedback_phase_model" not in evidence.decorate(
        [target], {}, hardware_key="a10g-host", backend="cuda_process")[0].metadata
    stamped = copied.copy(metadata={**copied.metadata, "v51_hardware_key": "a10g-host"})
    costs = AdaptiveFIFOController()._costs(stamped, _profile(stamped), time.monotonic())
    assert costs == {"startup": 6.25, "finish": 3.25, "delivery": 1.0}


def test_terminal_observation_requires_matching_backend_and_feedback(tmp_path, monkeypatch):
    job = _job(tmp_path, 1)
    profile = _profile(job)
    result = tmp_path / "scheduler_results" / "v511_feedback_node_1.json"
    result.write_text("{}")
    seen = []
    monkeypatch.setattr(
        "localml_scheduler.scheduler.v511_phase_evidence.read_completion_phase_sample",
        lambda **kwargs: seen.append(kwargs) or _sample(job),
    )
    monkeypatch.setattr(
        "localml_scheduler.scheduler.v511_phase_evidence.read_candidate_memory_receipt",
        lambda *_args, **_kwargs: {"schema": "v511_candidate_memory_observation_v1"},
    )
    evidence = V511PhaseEvidence()
    assert evidence.observe_terminal(job, profile, hardware_key="a10g-host",
                                     backend="cuda_process", memory_receipt_path=None,
                                     image_sha256=None, operator_envelope_mib=None) is False
    assert evidence.observe_terminal(job, profile, hardware_key="a10g-host",
                                     backend="mps_process", memory_receipt_path=result,
                                     image_sha256="sha256:" + "c" * 64,
                                     operator_envelope_mib=(3000, 4096)) is False
    assert not seen
    assert evidence.observe_terminal(job, profile, hardware_key="a10g-host",
                                     backend="cuda_process", memory_receipt_path=result,
                                     image_sha256="sha256:" + "c" * 64,
                                     operator_envelope_mib=(3000, 4096)) is True
    assert seen[0]["job_id"] == job.job_id
    assert evidence.observe_terminal(job, profile, hardware_key="a10g-host",
                                     backend="cuda_process", memory_receipt_path=result,
                                     image_sha256="sha256:" + "c" * 64,
                                     operator_envelope_mib=(3000, 4096)) is False
