"""Completed-source timing evidence for the opt-in generated-code scheduler."""

from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import re

from ..adapters.v511_completion_phases import read_completion_phase_sample
from ..adapters.v511_feedback_receipt import feedback_receipt_path
from ..domain import TrainingJob
from ..execution.candidate_memory_evidence import read_candidate_memory_receipt
from .v511_phase_envelope import bind_phase_observation, phase_model_from_completed


class V511PhaseEvidence:
    """Keep only verified completed observations; missing evidence abstains."""

    def __init__(self) -> None:
        self.completed: dict[str, dict] = {}

    def observe_terminal(
        self, job: TrainingJob, profile: dict | None, *,
        hardware_key: str, backend: str, memory_receipt_path: Path | None,
        image_sha256: str | None, operator_envelope_mib: tuple[int, int] | None,
    ) -> bool:
        if job.job_id in self.completed or profile is None:
            return False
        node_id = job.metadata.get("node_id")
        source = Path(job.baseline_model_path)
        result_name = job.config.runner_kwargs.get("result_path")
        if (job.metadata.get("placement_backend") != backend
                or not isinstance(node_id, str)
                or re.fullmatch(r"[A-Za-z0-9_-]+", node_id) is None
                or not isinstance(result_name, str)
                or memory_receipt_path is None or image_sha256 is None
                or operator_envelope_mib is None):
            return False
        result = Path(result_name)
        feedback = feedback_receipt_path(result, node_id)
        if not feedback.is_file() or feedback.is_symlink():
            return False
        sample = read_completion_phase_sample(
            job_id=job.job_id, node_id=node_id, hardware_key=hardware_key,
            source_path=source,
            training_receipt_path=source.parent / "working" / "v511_training_receipts.jsonl",
            worker_result_path=result, feedback_receipt_path=feedback,
        )
        read_candidate_memory_receipt(
            memory_receipt_path, node_id=node_id,
            source_sha256=sample["source_sha256"],
            image_sha256=image_sha256,
            operator_envelope_mib=operator_envelope_mib,
        )
        self.completed[job.job_id] = bind_phase_observation(sample, profile, backend=backend)
        return True

    def decorate(
        self, jobs: list[TrainingJob], profiles: dict[str, dict], *,
        hardware_key: str, backend: str,
    ) -> list[TrainingJob]:
        """Copy phase inputs into jobs; never mutate durable job metadata."""
        now = datetime.now(timezone.utc)
        result = []
        for job in jobs:
            metadata = {**job.metadata, "v51_backend": backend}
            profile = profiles.get(job.job_id)
            source = Path(job.baseline_model_path)
            digest = (sha256(source.read_bytes()).hexdigest()
                      if profile is not None and source.is_file() and not source.is_symlink()
                      else None)
            if digest is not None and not job.resume_from_checkpoint and not job.latest_checkpoint_path:
                independent = {}
                for sample in self.completed.values():
                    independent.setdefault(sample["source_sha256"], sample)
                model = phase_model_from_completed(
                    target_job_signature=job.packing.signature or job.job_id,
                    target_source_sha256=digest, target_profile=profile,
                    hardware_key=hardware_key, backend=backend,
                    completed=list(independent.values()), now=now,
                )
                if model is not None:
                    metadata["feedback_phase_model"] = model
                    metadata["v51_phase_model_ttl_seconds"] = 3600
            result.append(job.copy(metadata=metadata))
        return result
