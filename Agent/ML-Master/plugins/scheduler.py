"""Submit ML-Master scripts through the shared scheduler's raw-script runner."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import shutil
import stat
import sys
import tempfile
import threading
import time
from typing import Any

from .paths import MLEVOLVE_ROOT, MLMASTER_ROOT, expose_components

logger = logging.getLogger(__name__)


def _task_key_from_data_dir(data_dir: str | Path) -> str:
    path = Path(str(data_dir))
    if path.name == "public" and path.parent.name == "prepared":
        return path.parent.parent.name
    if path.name == "public":
        return path.parent.name
    return path.name


def _link_candidate_input(source_dir: Path, workspace: Path) -> None:
    """Give an isolated candidate the normal workspace input view."""
    dataset_view = workspace / "input"
    if dataset_view.is_symlink() or not dataset_view.is_dir():
        raise RuntimeError("candidate workspace input is missing or unsafe")
    link = source_dir / "input"
    if link.is_symlink():
        if link.resolve(strict=True) != dataset_view.resolve(strict=True):
            raise RuntimeError("candidate input link points outside the workspace input")
    elif link.exists():
        raise RuntimeError("candidate input path is not the trusted workspace link")
    else:
        link.symlink_to(dataset_view, target_is_directory=True)


def _publish_candidate_submission(source_dir: Path, workspace: Path, node_id: str) -> bool:
    """Copy an isolated candidate's completed submission to ML-Master's review path."""
    if re.fullmatch(r"[A-Za-z0-9_-]+", node_id) is None:
        raise ValueError("unsafe candidate ID")
    candidate_submission_dir = source_dir / "submission"
    try:
        candidate_dir_stat = candidate_submission_dir.lstat()
    except FileNotFoundError:
        return False
    if not stat.S_ISDIR(candidate_dir_stat.st_mode):
        raise RuntimeError("candidate submission directory is not a real directory")
    candidate_submission = candidate_submission_dir / f"submission_{node_id}.csv"
    try:
        candidate_stat = candidate_submission.lstat()
    except FileNotFoundError:
        return False
    if not stat.S_ISREG(candidate_stat.st_mode):
        raise RuntimeError("candidate submission is not a regular file")
    shared_dir = workspace / "submission"
    shared_dir.mkdir(mode=0o700, exist_ok=True)
    if not stat.S_ISDIR(shared_dir.lstat().st_mode):
        raise RuntimeError("shared submission path is not a real directory")
    destination = shared_dir / candidate_submission.name
    if destination.exists() or destination.is_symlink():
        raise RuntimeError("candidate submission already exists in shared workspace")
    temp_name = None
    fd = os.open(candidate_submission, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise RuntimeError("candidate submission changed during publication")
        temp_fd, temp_name = tempfile.mkstemp(prefix=f".submission_{node_id}.", dir=shared_dir)
        with os.fdopen(fd, "rb") as source_file, os.fdopen(temp_fd, "wb") as target_file:
            fd = -1
            shutil.copyfileobj(source_file, target_file)
            target_file.flush()
            os.fsync(target_file.fileno())
        os.link(temp_name, destination)
        return True
    finally:
        if fd >= 0:
            os.close(fd)
        if temp_name is not None:
            os.unlink(temp_name)


class SchedulerPlugin:
    def __init__(self, cfg: Any, *, hwkd_enabled: bool = False) -> None:
        self.cfg = cfg
        self.hwkd_enabled = hwkd_enabled
        self.workspace = Path(cfg.workspace_dir).resolve()
        self.client: Any = None
        self.service: Any = None
        self._client_init_lock = threading.Lock()

    def _scheduler_service_is_alive(self, client: Any) -> bool:
        """Check heartbeat liveness, falling back to live in-process thread state."""
        if client.scheduler_service_active():
            return True
        service = self.service
        if service is not None:
            thread = getattr(service, "_thread", None)
            if thread is not None and thread.is_alive():
                return True
        return False

    def _ensure_client(self) -> Any:
        with self._client_init_lock:
            if self.client is None:
                self.client = self._start_client()
            return self.client

    def _start_client(self) -> Any:
        root = expose_components()
        # The scheduler launches workers in new processes. Preserve access to
        # ML-Master and its package before MLEvolve so ML-Master's `utils` is
        # never shadowed.
        inherited = os.environ.get("PYTHONPATH", "")
        parts = [str(MLMASTER_ROOT), str(root), str(MLEVOLVE_ROOT)]
        os.environ["PYTHONPATH"] = os.pathsep.join(
            [*parts, *[part for part in inherited.split(os.pathsep) if part and part not in parts]]
        )
        from localml_scheduler.client import SchedulerClient
        from localml_scheduler.config import (
            PredictionSettings,
            SchedulerConfig,
            normalize_scheduler_decision_mode,
        )

        settings = SchedulerConfig(
            runtime_root=self.workspace / "working" / "scheduler_runtime"
        )
        settings.hardware_knowledge_graph.enabled = self.hwkd_enabled
        settings.hardware_feature_db.enabled = self.hwkd_enabled
        student_release = os.environ.get("LIGHTNING_STUDENT_RELEASE_PATH", "").strip()
        student_model = os.environ.get("LIGHTNING_STUDENT_MODEL_PATH", "").strip()
        if (
            student_release
            and student_model
            and os.environ.get("LIGHTNING_V511_PAIRED_TRAINING_EVIDENCE") != "1"
        ):
            settings.prediction = PredictionSettings(
                mode="ml_predictor",
                student_release_path=student_release,
                student_model_path=student_model,
                cpu_threads=1,
            )
        settings.gpu_scheduler.device_index = int(
            os.environ.get("LIGHTNING_SCHEDULER_GPU", "0")
        )
        decision_mode = os.environ.get("LIGHTNING_SCHEDULER_DECISION_MODE", "").strip()
        if decision_mode:
            settings.gpu_scheduler.scheduler_decision_mode = normalize_scheduler_decision_mode(
                decision_mode
            )
        budget_fraction = os.environ.get(
            "LIGHTNING_SCHEDULER_PREDICTED_BUDGET_FRACTION", ""
        ).strip()
        if budget_fraction:
            fraction = float(budget_fraction)
            stop_fraction = settings.gpu_scheduler.memory.live_admission_stop_fraction
            if not math.isfinite(fraction) or not 0 < fraction <= stop_fraction:
                raise ValueError(
                    "predicted budget fraction must be positive and at most "
                    "the live admission stop fraction"
                )
            settings.gpu_scheduler.memory.predicted_budget_fraction = fraction
        packing_backend = os.environ.get("LIGHTNING_SCHEDULER_PACKING_BACKEND", "").strip()
        if packing_backend:
            if packing_backend not in {"cuda_process", "mps_process"}:
                raise ValueError("unsupported scheduler packing backend")
            settings.gpu_scheduler.packing_backend = packing_backend
        elif settings.gpu_scheduler.scheduler_decision_mode == "adaptive_fifo_v511":
            settings.gpu_scheduler.packing_backend = "cuda_process"
        if os.environ.get("LIGHTNING_CANDIDATE_RUNNER_SOCKET", "").strip():
            # The private Docker runner does not forward the MPS daemon pipe.
            if packing_backend and packing_backend != "cuda_process":
                raise ValueError("isolated candidate runner requires cuda_process backend")
            settings.gpu_scheduler.packing_backend = "cuda_process"
        max_parallel_run = int(
            getattr(getattr(self.cfg, "exec", None), "max_parallel_run", 1) or 1
        )
        settings.gpu_scheduler.parallel_job_cap = max_parallel_run
        campaign_id = os.environ.get("LIGHTNING_V511_CAMPAIGN_ID", "").strip()
        if settings.gpu_scheduler.scheduler_decision_mode == "adaptive_fifo_v511":
            settings.gpu_scheduler.v511_campaign_id = campaign_id
            if (
                not os.environ.get("LIGHTNING_V511_OPAQUE_GPU_MIB", "").strip()
                and not os.environ.get("LIGHTNING_V511_OPAQUE_HOST_MIB", "").strip()
            ):
                target_gpu_hint = os.environ.get("LIGHTNING_TARGET_GPU_NAME", "").upper()
                default_gpu_mib = (
                    "10000"
                    if any(tag in target_gpu_hint for tag in ("A100", "H100", "B200"))
                    else "6000"
                )
                os.environ["LIGHTNING_V511_OPAQUE_GPU_MIB"] = default_gpu_mib
                os.environ["LIGHTNING_V511_OPAQUE_HOST_MIB"] = "8192"
            cap_env = os.environ.get("LIGHTNING_V511_PARALLEL_CAP", "").strip()
            if cap_env:
                settings.gpu_scheduler.parallel_job_cap = int(cap_env)
            else:
                from localml_scheduler.scheduler.hardware_concurrency import LEGACY_CEILING

                settings.gpu_scheduler.parallel_job_cap = min(max_parallel_run, LEGACY_CEILING)
            settings.gpu_scheduler.__post_init__()
        elif campaign_id:
            raise ValueError("v5.1.1 campaign ID requires adaptive_fifo_v511 decision mode")
        client = SchedulerClient(settings)
        if not client.scheduler_service_active():
            self.service = client.create_service().start(background=True)
            deadline = time.monotonic() + 10.0
            while not client.scheduler_service_active():
                if time.monotonic() >= deadline:
                    self.service.stop()
                    self.service = None
                    raise RuntimeError("Scheduler service did not become ready")
                time.sleep(0.1)
        return client

    def execute(
        self,
        code: str,
        node_id: str,
        *,
        prediction: dict[str, float] | None = None,
        prediction_error: str | None = None,
        static_report: dict[str, Any] | None = None,
        a10g_advisory: dict[str, float | str] | None = None,
        a10g_prediction_error: str | None = None,
        preflight_v3: Any = None,
    ):
        from interpreter.interpreter_parallel import ExecutionResult, Interpreter

        from localml_scheduler.adapters import mlevolve as _mlevolve_adapter
        from localml_scheduler.adapters.mlevolve import build_mlevolve_job

        uw_opaque_risk_reservation_metadata = getattr(
            _mlevolve_adapter, "uw_opaque_risk_reservation_metadata", lambda *_a, **_kw: {}
        )
        from localml_scheduler.adapters.perfseer_candidate import (
            CandidatePredictor, extract_timm_backbones, prediction_resource_requirements,
        )
        from localml_scheduler.adapters.candidate_runtime_calibration import CandidateRuntimeCalibrator
        from localml_scheduler.adapters.candidate_peak_calibration import CandidatePeakCalibrator

        runtime_estimate = None
        calibration_path = os.environ.get("LIGHTNING_PERFSEER_CALIBRATION_PATH")
        if prediction is not None and calibration_path:
            calibrator = CandidateRuntimeCalibrator(
                Path(calibration_path),
                task_key=_task_key_from_data_dir(self.cfg.data_dir),
                hardware_key=os.environ.get("MLEVOLVE_HWKG_HARDWARE_ID", ""),
                pretrained_artifact=CandidatePredictor(self.workspace).artifact,
                agent_key="mlmaster",
            )
            runtime_estimate = calibrator.estimate(code, prediction)

        predicted_resources = prediction_resource_requirements(prediction) if prediction else None
        peak_transfer_scope = None
        peak_path = os.environ.get("LIGHTNING_PERFSEER_PEAK_CALIBRATION_PATH")
        if prediction is not None and peak_path:
            peak_calibrator = CandidatePeakCalibrator(
                Path(peak_path),
                task_key=_task_key_from_data_dir(self.cfg.data_dir),
                hardware_key=os.environ.get("MLEVOLVE_HWKG_HARDWARE_ID", ""),
                pretrained_artifact=CandidatePredictor(self.workspace).artifact,
                agent_key="mlmaster",
            )
            predicted_resources = peak_calibrator.estimate(
                prediction, extract_timm_backbones(code),
            )
            peak_transfer_scope = peak_calibrator.transfer_scope

        safe_id = re.sub(r"[^A-Za-z0-9_-]", "_", str(node_id))
        source_dir = self.workspace / "working" / "scheduler_sources"
        result_dir = self.workspace / "working" / "scheduler_results"
        source_dir.mkdir(parents=True, exist_ok=True)
        result_dir.mkdir(parents=True, exist_ok=True)
        staged_enabled = bool(os.environ.get("LIGHTNING_PREFLIGHT_STAGED_IMAGE", "").strip())
        per_node_source = (
            staged_enabled
            or (preflight_v3 is not None)
            or os.environ.get("LIGHTNING_CANDIDATE_NODE_DIRECTORY") == "1"
        )
        if per_node_source:
            source_dir = source_dir / safe_id
            source_dir.mkdir(parents=True, exist_ok=True)
        source = source_dir / ("runfile.py" if per_node_source else f"runfile_{safe_id}.py")
        result_path = result_dir / f"result_{safe_id}.json"
        submitted_source = Interpreter.replace_submission_name(code, node_id)
        source.write_text(submitted_source, encoding="utf-8")
        task_key = _task_key_from_data_dir(self.cfg.data_dir)
        staged_manifest = None
        if staged_enabled and preflight_v3 is None:
            if task_key == "petfinder-pawpularity-score":
                from .preflight import prepare_petfinder_staged_manifest

                staged_manifest = prepare_petfinder_staged_manifest(
                    source, safe_id, Path(self.cfg.data_dir), self.workspace,
                )
            elif task_key == "seti-breakthrough-listen":
                from .preflight import prepare_seti_staged_manifest

                staged_manifest = prepare_seti_staged_manifest(
                    source, safe_id, Path(self.cfg.data_dir), self.workspace,
                )
            elif task_key == "cassava-leaf-disease-classification":
                from .preflight import prepare_cassava_staged_manifest

                staged_manifest = prepare_cassava_staged_manifest(
                    source, safe_id, Path(self.cfg.data_dir), self.workspace,
                )
            elif task_key == "uw-madison-gi-tract-image-segmentation":
                from .preflight import prepare_uw_madison_staged_manifest

                staged_manifest = prepare_uw_madison_staged_manifest(
                    source, safe_id, Path(self.cfg.data_dir), self.workspace,
                )
        candidate_socket = os.environ.get("LIGHTNING_CANDIDATE_RUNNER_SOCKET", "").strip()
        candidate_run_root = os.environ.get("LIGHTNING_CANDIDATE_RUN_ROOT", "").strip()
        if bool(candidate_socket) != bool(candidate_run_root):
            raise ValueError("candidate socket route requires both socket and run root")
        if candidate_socket:
            source_stat = source_dir.lstat()
            if (not stat.S_ISDIR(source_stat.st_mode)
                    or source_stat.st_uid != os.geteuid()
                    or source_stat.st_gid not in {1000, os.getegid()}):
                raise RuntimeError("candidate source directory has an unsafe owner or type")
            source_dir.chmod(stat.S_IMODE(source_stat.st_mode) | 0o070)
            _link_candidate_input(source_dir, self.workspace)
            for _sub in ("submission", "working"):
                _sub_dir = source_dir / _sub
                _sub_dir.mkdir(exist_ok=True)
                _sub_dir.chmod(stat.S_IMODE(_sub_dir.lstat().st_mode) | 0o070)
        elif per_node_source and (self.workspace / "input").is_dir():
            _link_candidate_input(source_dir, self.workspace)
        run_wd = self.workspace
        v3_handle = None
        if preflight_v3 is not None:
            from .preflight import write_v3_decision

            v3_handle = preflight_v3.submit_candidate(
                node_id=str(node_id),
                source_path=source,
                code=submitted_source,
                task_name=task_key,
                data_dir=Path(self.cfg.data_dir),
                run_wd=run_wd,
                target_gpu_name=os.environ.get("LIGHTNING_TARGET_GPU_NAME") or None,
            )
            v3_cur = v3_handle.poll()
            if not v3_cur.get("admission_allowed"):
                v3_handle.cancel("initial_rejected")
                preflight_v3.release_handle(str(node_id), v3_handle.source_sha256)
                decision_path = write_v3_decision(
                    run_wd=run_wd,
                    node_id=node_id,
                    decision=v3_cur,
                    execution_status="not_started",
                )
                return ExecutionResult(
                    term_out=[
                        f"Preflight v3 rejected candidate ({v3_cur.get('checker_status')}): {decision_path}",
                        *(item.get("message", "") for item in (v3_cur.get("diagnostics") or [])),
                    ],
                    exec_time=0.0,
                    exc_type="PreflightRejected",
                    exc_info={
                        "checker_status": v3_cur.get("checker_status"),
                        "admission_allowed": False,
                        "provisional": False,
                        "execution_status": "not_started",
                        "scheduler_started": False,
                        "report_path": str(decision_path),
                    },
                    exc_stack=[],
                )
        if (candidate_socket and os.environ.get("LIGHTNING_V511_CAMPAIGN_ID")
                and os.environ.get("LIGHTNING_DIRECT_FIRST_THREE", "1") == "1"):
            raise RuntimeError("v5.1.1 campaign cannot bypass scheduler admission with direct candidates")
        if candidate_socket and os.environ.get("LIGHTNING_DIRECT_FIRST_THREE", "1") == "1":
            direct_result = self._try_direct_candidate(
                node_id=str(node_id), source=source, result_path=result_path,
                static_report=static_report, staged_manifest=staged_manifest,
                predicted_resources=predicted_resources,
                candidate_socket=candidate_socket, candidate_run_root=candidate_run_root,
            )
            if direct_result is not None:
                _publish_candidate_submission(source_dir, self.workspace, safe_id)
                return direct_result
        client = self._ensure_client()
        job = build_mlevolve_job(
            workflow_id=str(self.cfg.exp_name),
            baseline_model_id=f"ml-master:{safe_id}",
            baseline_model_path=str(source),
            runner_target="localml_scheduler.adapters.mlevolve_runner:run_mlevolve_script_job",
            runner_kwargs={
                "script_path": str(source),
                "working_dir": str(self.workspace),
                "result_path": str(result_path),
                "timeout": int(self.cfg.exec.timeout),
                "candidate_python_executable": (
                    os.environ.get("LIGHTNING_CANDIDATE_PYTHON_EXECUTABLE") or sys.executable
                ),
                **({
                    "candidate_runner_socket": candidate_socket,
                    "candidate_run_root": candidate_run_root,
                } if candidate_socket else {}),
                **({"candidate_user": os.environ["LIGHTNING_CANDIDATE_USER"].strip()}
                   if os.environ.get("LIGHTNING_CANDIDATE_USER", "").strip() else {}),
            },
            task_type="ml_master_candidate",
            packing_eligible=(False if (v3_handle is not None and not v3_handle.requires_gpu) else True),
            max_epochs=(runtime_estimate.training_epochs if runtime_estimate else None),
            resource_requirements=predicted_resources,
            metadata={
                "node_id": str(node_id),
                **({"requires_gpu": False} if (v3_handle is not None and not v3_handle.requires_gpu) else {}),
                "supports_checkpoint_resume": False,
                "candidate_wall_timeout_seconds": int(self.cfg.exec.timeout),
                **uw_opaque_risk_reservation_metadata(
                    _task_key_from_data_dir(getattr(self.cfg, "data_dir", "")),
                    os.environ.get("LIGHTNING_UW_OPAQUE_VRAM_RISK_MB", ""),
                ),
                **({"perfseer_peak_transfer_scope": peak_transfer_scope}
                   if predicted_resources is not None
                   and predicted_resources.estimated_vram_mb is not None else {}),
                **({
                    "perfseer_candidate_runtime_seconds": runtime_estimate.total_seconds,
                    "perfseer_candidate_work_score_ms": runtime_estimate.work_score_ms,
                    "perfseer_runtime_scope": "soft_complete_script",
                } if runtime_estimate else {}),
                **({
                    "perfseer_a10_advisory": prediction,
                    "perfseer_prediction_scope": "timm_backbone_only",
                    "perfseer_hardware_transfer": (
                        ("A10_to_A10G_experimental_proxy"
                         if peak_transfer_scope == "experimental_a10_backbone_proxy_pilot"
                         else "A10_to_A10G_empirical_peak")
                        if predicted_resources is not None
                        and predicted_resources.estimated_vram_mb is not None
                        else "A10_to_A10G_uncalibrated"
                    ),
                } if prediction else {}),
                **({"perfseer_unavailable_reason": prediction_error} if prediction_error else {}),
                **({"perfseer_a10g_advisory": a10g_advisory} if a10g_advisory else {}),
                **({"perfseer_a10g_unavailable_reason": a10g_prediction_error}
                   if a10g_prediction_error else {}),
            },
        )
        if v3_handle is not None:
            from .preflight import write_v3_decision

            submitted = client.submit(job)
            late_handled = False
            late_decision = None
            late_raced_with_gpu = False
            cancel_requested = False
            try:
                while True:
                    state = client.inspect(submitted.job_id)
                    if state is None:
                        raise RuntimeError(f"Scheduler lost ML-Master job {submitted.job_id}")
                    if state.status.value in {"COMPLETED", "FAILED", "CANCELLED"}:
                        break
                    cur = v3_handle.poll()
                    if cur.get("terminal") and not cur.get("admission_allowed") and not late_handled:
                        late_handled = True
                        late_decision = cur
                        if state.status.value in {"PENDING", "READY"} and not getattr(state, "started_at", None):
                            client.cancel(submitted.job_id)
                            cancel_requested = True
                        else:
                            late_raced_with_gpu = True
                    if not self._scheduler_service_is_alive(client):
                        raise RuntimeError("Scheduler service stopped while ML-Master job was queued")
                    time.sleep(0.5)
                final_decision = late_decision if late_decision is not None else v3_handle.poll()
                started = bool(getattr(state, "started_at", None))
                if state.status.value == "CANCELLED" and not started:
                    execution_status = "cancelled_before_start"
                elif state.status.value == "CANCELLED":
                    execution_status = "cancelled"
                elif state.status.value == "FAILED":
                    execution_status = "failed"
                else:
                    execution_status = "completed"
                decision_path = write_v3_decision(
                    run_wd=run_wd,
                    node_id=node_id,
                    decision=final_decision,
                    execution_status=execution_status,
                    scheduler_job_id=submitted.job_id,
                    cancel_requested=cancel_requested,
                    late_rejection_raced_with_gpu=late_raced_with_gpu,
                )
                if execution_status == "cancelled_before_start" and not final_decision.get("admission_allowed"):
                    return ExecutionResult(
                        term_out=[
                            f"Preflight v3 rejected candidate ({final_decision.get('checker_status')}): {decision_path}",
                            *(item.get("message", "") for item in (final_decision.get("diagnostics") or [])),
                        ],
                        exec_time=0.0,
                        exc_type="PreflightRejected",
                        exc_info={
                            "checker_status": final_decision.get("checker_status"),
                            "admission_allowed": False,
                            "provisional": False,
                            "execution_status": "cancelled_before_start",
                            "scheduler_job_id": submitted.job_id,
                            "scheduler_started": False,
                            "report_path": str(decision_path),
                        },
                        exc_stack=[],
                    )
                if not result_path.exists():
                    if state.status.value == "FAILED" and started:
                        return ExecutionResult(
                            term_out=[f"Scheduler job {submitted.job_id} ended {state.status.value}: {state.status_reason}"],
                            exec_time=0.0,
                            exc_type="SchedulerJobFailed",
                            exc_info={
                                "scheduler_job_id": submitted.job_id,
                                "scheduler_started": True,
                                "status_reason": state.status_reason,
                            },
                            exc_stack=[],
                        )
                    raise RuntimeError(
                        f"Scheduler job {submitted.job_id} ended {state.status.value}: {state.status_reason}"
                    )
                result = json.loads(result_path.read_text(encoding="utf-8"))
                if candidate_socket:
                    _publish_candidate_submission(source_dir, self.workspace, safe_id)
                    if os.environ.get("LIGHTNING_V511_CAMPAIGN_ID"):
                        try:
                            from localml_scheduler.adapters.v511_feedback_receipt import (
                                feedback_receipt_path, write_feedback_receipt,
                            )

                            if result.get("v511_source_sha256") != hashlib.sha256(source.read_bytes()).hexdigest():
                                raise ValueError("worker result source identity changed")
                            write_feedback_receipt(
                                feedback_receipt_path(result_path, safe_id),
                                job_id=submitted.job_id, source_path=source,
                                status=state.status.value, finished_at=state.finished_at,
                                terminal_monotonic_ns=result.get("v511_terminal_monotonic_ns"),
                            )
                        except (OSError, ValueError, TypeError, KeyError, ImportError) as error:
                            logger.warning("v5.1.1 feedback timing abstained: %s", type(error).__name__)
                base_exc_info = dict(result.get("exc_info") or {})
                base_exc_info.update({
                    "checker_status": final_decision.get("checker_status"),
                    "admission_allowed": bool(final_decision.get("admission_allowed")),
                    "provisional": bool(final_decision.get("provisional")),
                    "execution_status": execution_status,
                    "late_rejection_raced_with_gpu": late_raced_with_gpu,
                    "scheduler_job_id": submitted.job_id,
                    "scheduler_started": started,
                    "report_path": str(decision_path),
                })
                return ExecutionResult(
                    term_out=list(result.get("term_out") or []),
                    exec_time=float(result.get("exec_time") or 0.0),
                    exc_type=result.get("exc_type"),
                    exc_info=base_exc_info,
                    exc_stack=result.get("exc_stack"),
                )
            finally:
                v3_handle.cancel("execution_finished")
                preflight_v3.release_handle(str(node_id), v3_handle.source_sha256)
        from Preflight_checker.plugin import submit_with_speculation

        submitted, preflight_decision = submit_with_speculation(
            client, job, submitted_source, source, self.workspace, str(node_id), static_report,
            execution_timeout_seconds=int(self.cfg.exec.timeout),
            staged_manifest=staged_manifest,
        )
        if submitted is None:
            status = preflight_decision.get("status") if preflight_decision else None
            if status not in {
                "staged_static_rejected", "staged_contract_missing", "staged_rejected",
            }:
                raise RuntimeError(f"Preflight submission failed: {preflight_decision!r}")
            return ExecutionResult(
                term_out=[f"Preflight did not submit candidate: {preflight_decision!r}"],
                exec_time=0.0,
                exc_type="PreflightRejected",
                exc_info={
                    "scheduler_started": False,
                    "preflight_status": preflight_decision.get("status") if preflight_decision else None,
                    "preflight_reason": preflight_decision.get("reason") if preflight_decision else None,
                },
                exc_stack=[],
            )
        while True:
            state = client.inspect(submitted.job_id)
            if state is None:
                raise RuntimeError(f"Scheduler lost ML-Master job {submitted.job_id}")
            if state.status.value in {"COMPLETED", "FAILED", "CANCELLED"}:
                break
            if not self._scheduler_service_is_alive(client):
                raise RuntimeError("Scheduler service stopped while ML-Master job was queued")
            time.sleep(0.5)
        if preflight_decision is not None and preflight_decision["status"] in {
            "probe_rejected", "staged_rejected",
        }:
            started = bool(getattr(state, "started_at", None))
            staged = preflight_decision["status"] == "staged_rejected"
            return ExecutionResult(
                term_out=[f"Preflight rejected candidate: {preflight_decision!r}"],
                exec_time=0.0,
                exc_type=("StagedPreflightFailed" if staged else "CPUProbeFailed") if started else "PreflightRejected",
                exc_info={"report_path": str(self.workspace / "preflight" / str(node_id) / ("decision.json" if staged else "report.json")),
                          "scheduler_job_id": submitted.job_id, "scheduler_started": started},
                exc_stack=[],
            )
        if result_path.exists():
            result = json.loads(result_path.read_text(encoding="utf-8"))
            if candidate_socket:
                _publish_candidate_submission(source_dir, self.workspace, safe_id)
                if os.environ.get("LIGHTNING_V511_CAMPAIGN_ID"):
                    try:
                        from localml_scheduler.adapters.v511_feedback_receipt import (
                            feedback_receipt_path, write_feedback_receipt,
                        )

                        if result.get("v511_source_sha256") != hashlib.sha256(source.read_bytes()).hexdigest():
                            raise ValueError("worker result source identity changed")
                        write_feedback_receipt(
                            feedback_receipt_path(result_path, safe_id),
                            job_id=submitted.job_id, source_path=source,
                            status=state.status.value, finished_at=state.finished_at,
                            terminal_monotonic_ns=result.get("v511_terminal_monotonic_ns"),
                        )
                    except (OSError, ValueError, TypeError, KeyError, ImportError) as error:
                        logger.warning("v5.1.1 feedback timing abstained: %s", type(error).__name__)
            return ExecutionResult(
                term_out=list(result.get("term_out") or []),
                exec_time=float(result.get("exec_time") or 0.0),
                exc_type=result.get("exc_type"),
                exc_info=result.get("exc_info"),
                exc_stack=result.get("exc_stack"),
            )
        raise RuntimeError(
            f"Scheduler job {submitted.job_id} ended {state.status.value}: {state.status_reason}"
        )

    def _try_direct_candidate(
        self, *, node_id: str, source: Path, result_path: Path,
        static_report: dict[str, Any] | None, staged_manifest: Path | None,
        predicted_resources: Any, candidate_socket: str, candidate_run_root: str,
    ):
        """Use a reserved direct slot before starting the overflow scheduler."""
        from interpreter.interpreter_parallel import ExecutionResult
        from localml_scheduler.execution.direct_admission import SharedDirectAdmission
        from localml_scheduler.execution.direct_campaign import run_prepared_direct
        from Preflight_checker.plugin import (
            immutable_candidate_staged_spec, staged_spec_from_environment,
        )

        if static_report is None or static_report.get("admitted") is not True:
            raise RuntimeError("direct route requires the successful static check")
        if staged_manifest is None:
            return ExecutionResult(
                term_out=["Staged CPU manifest unavailable; candidate was not executed."],
                exec_time=0.0,
                exc_type="PreflightRejected",
                exc_info={"scheduler_started": False, "direct_started": False,
                          "preflight_status": "staged_contract_missing"},
                exc_stack=[],
            )
        budget_text = os.environ.get("LIGHTNING_DIRECT_MEMORY_BUDGET_MB", "").strip()
        fallback_text = os.environ.get("LIGHTNING_DIRECT_FALLBACK_PEAK_MB", "").strip()
        if not budget_text or not fallback_text:
            raise RuntimeError("direct route requires verified memory budget and fallback peak")
        budget = float(budget_text)
        fallback_peak = float(fallback_text)
        estimated_peak = getattr(predicted_resources, "estimated_vram_mb", None)
        peak_mb = max(fallback_peak, float(estimated_peak)) if estimated_peak is not None else fallback_peak
        direct_slots = int(self.cfg.exec.max_parallel_run)
        admission = SharedDirectAdmission(
            Path(candidate_run_root) / "direct_admission.sqlite",
            memory_budget_mb=budget, direct_slots=direct_slots,
        )
        staged_factory = (
            immutable_candidate_staged_spec
            if _task_key_from_data_dir(getattr(self.cfg, "data_dir", ""))
            in {"cassava-leaf-disease-classification",
                "uw-madison-gi-tract-image-segmentation"}
            else staged_spec_from_environment
        )
        staged = staged_factory(staged_manifest, self.workspace, source)
        decision, payload = run_prepared_direct(
            admission, node_id, peak_mb, source, Path(candidate_run_root),
            self.workspace, Path(candidate_socket), int(self.cfg.exec.timeout),
            static_report, staged,
        )
        if decision == "scheduler":
            return None
        if decision != "direct":
            raise RuntimeError(f"direct candidate admission failed: {decision}")
        preflight_decision, isolated = payload
        if isolated is None:
            result = ExecutionResult(
                term_out=[f"Preflight did not start candidate: {preflight_decision!r}"],
                exec_time=0.0, exc_type="PreflightRejected",
                exc_info={"scheduler_started": False, "direct_started": False,
                          "preflight_status": preflight_decision.get("status")},
                exc_stack=[],
            )
        else:
            output = (isolated.stdout + isolated.stderr).splitlines(keepends=True) or [""]
            exc_type = (
                "StagedPreflightFailed" if preflight_decision.get("status") == "staged_rejected" else
                "CandidateCancelled" if isolated.cancelled else
                "TimeoutError" if isolated.timed_out else
                "RuntimeError" if isolated.exit_code != 0 else None
            )
            result = ExecutionResult(
                term_out=output, exec_time=isolated.elapsed_seconds,
                exc_type=exc_type,
                exc_info={"direct_started": True, "direct_node_id": node_id,
                          "candidate_exit_code": isolated.exit_code,
                          "candidate_timed_out": isolated.timed_out,
                          "candidate_cancelled": isolated.cancelled,
                          "report_path": str(self.workspace / "preflight" / node_id / "decision.json"),
                          "preflight_status": preflight_decision.get("status")},
                exc_stack=[],
            )
        result_path.write_text(json.dumps({
            "term_out": result.term_out, "exec_time": result.exec_time,
            "exc_type": result.exc_type, "exc_info": result.exc_info,
            "exc_stack": result.exc_stack,
        }, sort_keys=True) + "\n", encoding="utf-8")
        return result

    def close(self) -> None:
        if self.service is not None:
            self.service.stop()
            self.service = None
