"""
Python interpreter for executing code snippets via subprocess.
- Executes code in a separate Python process (avoids CUDA/fork issues).
- Captures stdout/stderr, exceptions and stack traces, execution time limit.
- Supports multiple parallel slots (max_parallel_run) with CPU pinning.
"""

import ctypes
import hashlib
import logging
import json
import inspect
import os
import re
import shutil
import signal
import stat
import sys
import tempfile
import threading
import time
import traceback
import subprocess
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime, timezone
from multiprocessing import Lock
from pathlib import Path

import humanize
from dataclasses_json import DataClassJsonMixin

logger = logging.getLogger("MLEvolve")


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
    if not source_dir.resolve(strict=True).is_relative_to(workspace.resolve(strict=True)):
        raise RuntimeError("candidate source must stay inside its workspace")
    link = source_dir / "input"
    if link.is_symlink():
        if link.resolve(strict=True) != dataset_view.resolve(strict=True):
            raise RuntimeError("candidate input link points outside the workspace input")
    elif link.exists():
        raise RuntimeError("candidate input path is not the trusted workspace link")
    else:
        # Both the controller and isolated worker mount this run at different
        # absolute paths. A relative link keeps the same input view in both.
        link.symlink_to(os.path.relpath(dataset_view, source_dir), target_is_directory=True)


def _publish_candidate_submission(source_dir: Path, workspace: Path, node_id: str) -> bool:
    """Publish a completed isolated CSV at the path used by MLEvolve review."""
    if re.fullmatch(r"[A-Za-z0-9_-]+", node_id) is None:
        raise ValueError("unsafe candidate ID")
    submission_dir = source_dir / "submission"
    try:
        directory_stat = submission_dir.lstat()
    except FileNotFoundError:
        return False
    if not stat.S_ISDIR(directory_stat.st_mode):
        raise RuntimeError("candidate submission directory is not a real directory")
    source = None
    for candidate in (submission_dir / f"submission_{node_id}.csv", submission_dir / "submission.csv"):
        try:
            candidate_stat = candidate.lstat()
        except FileNotFoundError:
            continue
        if not stat.S_ISREG(candidate_stat.st_mode):
            raise RuntimeError("candidate submission is not a regular file")
        source = candidate
        break
    if source is None:
        return False
    shared_dir = workspace / "submission"
    shared_dir.mkdir(mode=0o700, exist_ok=True)
    if not stat.S_ISDIR(shared_dir.lstat().st_mode):
        raise RuntimeError("shared submission path is not a real directory")
    destination = shared_dir / f"submission_{node_id}.csv"
    if destination.exists() or destination.is_symlink():
        raise RuntimeError("candidate submission already exists in shared workspace")
    fd = os.open(source, os.O_RDONLY | os.O_NOFOLLOW)
    temp_name = None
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

@dataclass
class ExecutionResult(DataClassJsonMixin):
    """
    Result of executing a code snippet in the interpreter.
    Contains the output, execution time, and exception information.
    """

    term_out: list[str]
    exec_time: float
    exc_type: str | None
    exc_info: dict | None = None
    exc_stack: list[tuple] | None = None



class Interpreter:
    def __init__(
        self,
        working_dir: Path | str,
        timeout: int = 3600,
        agent_file_name: str = "runfile.py",
        max_parallel_run: int = 3,
        cfg=None,
        **kwargs,
    ):
        """
        Executes Python code in subprocess(es). No fork/multiprocessing.Process to avoid CUDA issues.

        Args:
            working_dir: working directory of the agent
            timeout: timeout per code execution (seconds)
            agent_file_name: base name for runfile (actual names are runfile_0.py, ...)
            max_parallel_run: max concurrent execution slots
            cfg: config (start_cpu_id, cpu_number, agent.search.parallel_search_num)
        """
        self.working_dir = Path(working_dir).resolve()
        assert self.working_dir.exists(), f"Working directory {self.working_dir} does not exist"
        self.cfg = cfg
        self.timeout = timeout
        if type(max_parallel_run) is not int or max_parallel_run < 1:
            raise ValueError("max_parallel_run must be a positive integer")
        self.max_parallel_run = max_parallel_run
        self.agent_file_name = [f"runfile_{i}.py" for i in range(self.max_parallel_run)]
        self.current_parallel_run = 0
        self.status_map = [0] * self.max_parallel_run
        self.start_cpu_id = int(cfg.start_cpu_id) if cfg else 0
        self.cpu_number = int(cfg.cpu_number) if cfg else 1
        if self.cpu_number < 1:
            raise ValueError("cpu_number must be a positive integer")
        self.lock = Lock()
        self._procs_lock = threading.Lock()
        self._active_procs: dict[int, subprocess.Popen] = {}
        self._serialize_gpu_execution = os.environ.get("MLEVOLVE_SERIAL_GPU_EXECUTION") == "1"
        self._gpu_execution_lock = threading.Lock()
        events_file = os.environ.get("MLEVOLVE_BASELINE_EVENTS_FILE")
        self._baseline_events_file = Path(events_file) if events_file else None
        self._trace_lock = threading.Lock()
        if os.environ.get("LIGHTNING_HOST_CANDIDATE_ISOLATION") == "1":
            if sys.platform != "linux":
                raise RuntimeError("host candidate isolation requires Linux")
            libc = ctypes.CDLL(None, use_errno=True)
            if libc.prctl(4, 0, 0, 0, 0) != 0:  # PR_SET_DUMPABLE=0
                error = ctypes.get_errno()
                raise OSError(error, os.strerror(error))
        self._scheduler_lock = threading.Lock()
        self._scheduler_client = None
        self._scheduler_service = None
        self._predictor = None
        self._predictor_hint_lock = threading.Lock()
        self._prepared_predictor_hints: dict[str, tuple[dict | None, str | None]] = {}
        self._a10g_predictor = None
        self._a10g_hint_lock = threading.Lock()
        self._prepared_a10g_hints: dict[str, tuple[dict | None, str | None]] = {}
        self._peak_calibrator = None
        self.preflight_check = None
        self._preflight_v3 = None
        self._preflight_v3_lock = threading.Lock()
        plugins = {item.strip().lower() for item in os.environ.get("LIGHTNING_PLUGINS", "").split(",")}
        self.scheduler_enabled = "scheduler" in plugins
        self.predictor_enabled = "predictor" in plugins
        self.hwkd_enabled = "hwkd" in plugins
        self.preflight_v3_enabled = (
            "preflight" in plugins and os.environ.get("LIGHTNING_PREFLIGHT_V3") == "1"
        )
        if self.scheduler_enabled and os.environ.get("LIGHTNING_CANDIDATE_RUNNER_SOCKET", "").strip():
            project_root = Path(__file__).resolve().parents[3]
            if str(project_root) not in sys.path:
                sys.path.insert(0, str(project_root))
            from localml_scheduler.adapters import mlevolve_runner

            if getattr(mlevolve_runner, "CANDIDATE_SOCKET_ROUTE_VERSION", 0) < 1:
                raise RuntimeError(
                    "Deployed scheduler worker lacks the candidate socket route; "
                    "refusing to run generated code inside the controller"
                )
        calibration_path = os.environ.get("LIGHTNING_PERFSEER_CALIBRATION_PATH")
        if self.predictor_enabled and calibration_path:
            from localml_scheduler.adapters.candidate_runtime_calibration import CandidateRuntimeCalibrator
            from localml_scheduler.adapters.perfseer_candidate import CandidatePredictor

            CandidateRuntimeCalibrator(
                Path(calibration_path),
                task_key=_task_key_from_data_dir(getattr(cfg, "data_dir", "")),
                hardware_key=os.environ.get("MLEVOLVE_HWKG_HARDWARE_ID", ""),
                pretrained_artifact=CandidatePredictor(self.working_dir).artifact,
                agent_key="mlevolve",
            )
        peak_calibration_path = os.environ.get("LIGHTNING_PERFSEER_PEAK_CALIBRATION_PATH")
        if self.predictor_enabled and peak_calibration_path:
            from localml_scheduler.adapters.candidate_peak_calibration import CandidatePeakCalibrator
            from localml_scheduler.adapters.perfseer_candidate import CandidatePredictor

            self._peak_calibrator = CandidatePeakCalibrator(
                Path(peak_calibration_path),
                task_key=_task_key_from_data_dir(getattr(cfg, "data_dir", "")),
                hardware_key=os.environ.get("MLEVOLVE_HWKG_HARDWARE_ID", ""),
                pretrained_artifact=CandidatePredictor(self.working_dir).artifact,
                agent_key="mlevolve",
            )
        if "preflight" in plugins and not self.preflight_v3_enabled:
            project_root = Path(__file__).resolve().parents[3]
            if str(project_root) not in sys.path:
                sys.path.insert(0, str(project_root))
            from Preflight_checker.preflight import check_source
            from Preflight_checker.plugin import DockerStaticChecker
            if os.environ.get("LIGHTNING_PREFLIGHT_DOCKER_IMAGE"):
                check_source = DockerStaticChecker(os.environ["LIGHTNING_PREFLIGHT_DOCKER_IMAGE"])
            try:
                inspect.signature(check_source).bind(
                    "pass", filename="<startup-check>",
                    execution_timeout_seconds=self.timeout,
                    working_directory=self.working_dir,
                )
            except (TypeError, ValueError) as exc:
                raise RuntimeError(
                    "Loaded preflight check_source is incompatible with the executor's "
                    "execution_timeout_seconds argument; verify the deployed checker version"
                ) from exc
            self.preflight_check = check_source
        elif self.preflight_v3_enabled:
            self._ensure_preflight_v3()

    def _candidate_queue_wait_seconds(self) -> float:
        """Cover every outstanding search task when GPU admission is serial."""
        agent_cfg = getattr(self.cfg, "agent", None)
        search_cfg = getattr(agent_cfg, "search", None)
        # Initial drafts are all submitted before the search loop and each
        # completion can refill one task. They can outnumber GPU slots.
        max_pending = max(
            self.max_parallel_run,
            6 if (os.environ.get("LIGHTNING_SCHEDULER_DECISION_MODE") == "adaptive_fifo_v511"
                  and os.environ.get("LIGHTNING_V511_CAMPAIGN_ID")) else 1,
            int(getattr(agent_cfg, "initial_drafts", 0) or 0),
            int(getattr(search_cfg, "parallel_search_num", 0) or 0),
        )
        # One additional candidate timeout covers admission and cleanup lag.
        return max_pending * self.timeout

    def terminate_all_subprocesses(self) -> None:
        """Terminate all active subprocesses (for graceful Ctrl+C exit)."""
        with self._procs_lock:
            procs = list(self._active_procs.items())
            self._active_procs.clear()
        for slot_id, proc in procs:
            try:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
            except Exception as e:
                logger.warning(f"Error terminating subprocess slot {slot_id}: {e}")
        self.cleanup_session(-1)

    def check_current_status(self):
        """Check current parallel run number."""
        return self.current_parallel_run < self.max_parallel_run

    def isolate_submission_path(self, code: str, _id) -> str:
        """Per-process submission filename to avoid write conflicts."""
        target = f"submission_{_id}.csv"

        code = code.replace("submission/submission.csv", f"submission/{target}")
        code = code.replace("/submission.csv", f"/{target}")

        for quote in ("'", '"'):
            code = code.replace(
                f"to_csv({quote}submission.csv",
                f"to_csv({quote}submission/{target}",
            )

        for quote in ("'", '"'):
            code = code.replace(f"{quote}submission.csv{quote}", f"{quote}{target}{quote}")

        return code
    
    def isolate_model_path(self, code, _id):
        """Replace generic model filenames in code to avoid multi-process conflicts."""
        if '.pth' not in code and '.bin' not in code and '.pt' not in code:
            return code

        modified_code = code

        generic_model_names = [
            "best_model.pth",
            "best_model.bin",
            "best_model.pt",
            "model_best.pth",
            "model_best.bin",
            "model_best.pt",
            "model.pth",
            "model.pt",
            "model.bin",
            "checkpoint.pth",
            "checkpoint.pt",
            "checkpoint.bin",
        ]

        generic_model_names.sort(key=len, reverse=True)

        for filename in generic_model_names:
            if filename not in modified_code:
                continue

            name, ext = filename.rsplit('.', 1)
            new_filename = f"{name}_{_id}.{ext}"

            modified_code = modified_code.replace(f"/{filename}", f"/{new_filename}")
            modified_code = modified_code.replace(f'"{filename}"', f'"{new_filename}"')
            modified_code = modified_code.replace(f"'{filename}'", f"'{new_filename}'")

        return modified_code
    
    def cleanup_session(self, process_id: int = -1) -> None:
        """Clean up resources for the given process slot."""
        if process_id < 0 and self._scheduler_service is not None:
            self._scheduler_service.stop()
            self._scheduler_service = None
        if process_id < 0 and self._preflight_v3 is not None:
            self._preflight_v3.close()
            self._preflight_v3 = None

    def _ensure_preflight_v3(self):
        with self._preflight_v3_lock:
            if self._preflight_v3 is not None:
                return self._preflight_v3
            from engine.preflight_v3 import PreflightV3Coordinator

            max_workers = int(os.environ.get("LIGHTNING_PREFLIGHT_MAX_WORKERS", "4"))
            cpu_timeout = int(os.environ.get("LIGHTNING_PREFLIGHT_CPU_TIMEOUT_SECONDS", "300"))
            reduced = os.environ.get("LIGHTNING_PREFLIGHT_REDUCED_WORKLOAD", "1") != "0"
            self._preflight_v3 = PreflightV3Coordinator(
                max_workers=max_workers,
                cpu_timeout_seconds=cpu_timeout,
                reduced_workload=reduced,
            )
            return self._preflight_v3

    def _submit_v3_preflight(self, code: str, node_id, source_path: Path, run_wd: Path):
        data_dir = Path(str(getattr(self.cfg, "data_dir", "") or run_wd / "input"))
        task_name = _task_key_from_data_dir(getattr(self.cfg, "data_dir", "")) or str(
            getattr(self.cfg, "exp_id", "mlevolve_task")
        )
        coord = self._ensure_preflight_v3()
        return coord.submit_candidate(
            node_id=str(node_id),
            source_path=source_path,
            code=code,
            task_name=task_name,
            data_dir=data_dir,
            run_wd=run_wd,
            target_gpu_name=os.environ.get("LIGHTNING_TARGET_GPU_NAME") or None,
        )

    @staticmethod
    def _write_v3_decision(
        *,
        run_wd: Path,
        node_id,
        decision: dict,
        execution_status: str,
        scheduler_job_id: str | None = None,
        cancel_requested: bool = False,
        late_rejection_raced_with_gpu: bool = False,
    ) -> Path:
        safe_id = re.sub(r"[^A-Za-z0-9_-]", "_", str(node_id))
        decision_path = run_wd / "preflight" / safe_id / "decision_v3.json"
        decision_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "checker_status": decision.get("checker_status"),
            "admission_allowed": bool(decision.get("admission_allowed")),
            "provisional": bool(decision.get("provisional")),
            "validated": bool(decision.get("validated")),
            "execution_status": execution_status,
            "request_id": decision.get("request_id"),
            "candidate_hash": decision.get("candidate_hash"),
            "manifest_hash": decision.get("manifest_hash"),
            "scheduler_job_id": scheduler_job_id,
            "cancel_requested": cancel_requested,
            "late_rejection_raced_with_gpu": late_rejection_raced_with_gpu,
            "diagnostics": decision.get("diagnostics") or [],
            "report": decision.get("report"),
        }
        decision_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return decision_path

    def _ensure_scheduler_client(self):
        with self._scheduler_lock:
            if self._scheduler_client is not None:
                return self._scheduler_client
            project_root = Path(__file__).resolve().parents[3]
            inherited = os.environ.get("PYTHONPATH", "")
            paths = [str(Path(__file__).resolve().parents[1]), str(project_root)]
            os.environ["PYTHONPATH"] = os.pathsep.join(
                [*paths, *[part for part in inherited.split(os.pathsep) if part and part not in paths]]
            )
            if str(project_root) not in sys.path:
                sys.path.insert(0, str(project_root))
            from localml_scheduler.client import SchedulerClient
            from localml_scheduler.config import (
                PredictionSettings,
                SchedulerConfig,
                normalize_scheduler_decision_mode,
            )

            settings = SchedulerConfig(runtime_root=self.working_dir / "scheduler_runtime")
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
            settings.gpu_scheduler.parallel_job_cap = self.max_parallel_run
            decision_mode = os.environ.get("LIGHTNING_SCHEDULER_DECISION_MODE", "").strip()
            campaign_id = os.environ.get("LIGHTNING_V511_CAMPAIGN_ID", "").strip()
            if decision_mode:
                settings.gpu_scheduler.scheduler_decision_mode = normalize_scheduler_decision_mode(
                    decision_mode
                )
            elif self.max_parallel_run > 1:
                settings.gpu_scheduler.scheduler_decision_mode = "adaptive_fifo_v511"
                if not campaign_id:
                    raw_campaign = str(getattr(self.cfg, "exp_name", "") or "mlevolve-campaign")
                    campaign_id = re.sub(r"[^A-Za-z0-9._-]+", "-", raw_campaign).replace("..", "-").strip("-") or "mlevolve-campaign"
            if settings.gpu_scheduler.scheduler_decision_mode == "adaptive_fifo_v511":
                settings.gpu_scheduler.v511_campaign_id = campaign_id
                if os.environ.get("LIGHTNING_V511_PAIRED_TRAINING_EVIDENCE") == "1":
                    if not self.predictor_enabled:
                        raise ValueError("paired v5.1.1 run requires the separate predictor plugin")
                    from localml_scheduler.adapters.v511_predictor_configuration import (
                        configure_v511_released_predictor,
                    )
                    configure_v511_released_predictor(settings, project_root)
                elif (
                    not os.environ.get("LIGHTNING_V511_OPAQUE_GPU_MIB", "").strip()
                    and not os.environ.get("LIGHTNING_V511_OPAQUE_HOST_MIB", "").strip()
                ):
                    target_gpu_hint = os.environ.get("LIGHTNING_TARGET_GPU_NAME", "").upper()
                    default_gpu_mib = "10000" if ("A100" in target_gpu_hint or "H100" in target_gpu_hint or "B200" in target_gpu_hint) else "6000"
                    os.environ["LIGHTNING_V511_OPAQUE_GPU_MIB"] = default_gpu_mib
                    os.environ["LIGHTNING_V511_OPAQUE_HOST_MIB"] = "8192"
                cap_env = os.environ.get("LIGHTNING_V511_PARALLEL_CAP", "").strip()
                if cap_env:
                    parallel_cap = int(cap_env)
                    if parallel_cap < 1:
                        raise ValueError("LIGHTNING_V511_PARALLEL_CAP must be >= 1")
                    settings.gpu_scheduler.parallel_job_cap = parallel_cap
                else:
                    from localml_scheduler.scheduler.hardware_concurrency import LEGACY_CEILING
                    # The shared agent setting is a physical ceiling. The
                    # controller owns N within its A10G range.
                    settings.gpu_scheduler.parallel_job_cap = min(
                        self.max_parallel_run, LEGACY_CEILING)
            elif campaign_id:
                raise ValueError("v5.1.1 campaign ID requires adaptive_fifo_v511 decision mode")
            packing_backend = os.environ.get("LIGHTNING_SCHEDULER_PACKING_BACKEND", "").strip()
            if packing_backend:
                if packing_backend not in {"cuda_process", "mps_process"}:
                    raise ValueError("unsupported scheduler packing backend")
                settings.gpu_scheduler.packing_backend = packing_backend
            elif settings.gpu_scheduler.scheduler_decision_mode == "adaptive_fifo_v511":
                settings.gpu_scheduler.packing_backend = "cuda_process"
            if settings.gpu_scheduler.scheduler_decision_mode == "adaptive_fifo_v511":
                settings.gpu_scheduler.__post_init__()
            client = SchedulerClient(settings)
            if not client.scheduler_service_active():
                service = client.create_service().start(background=True)
                deadline = time.monotonic() + 10.0
                while not client.scheduler_service_active():
                    if time.monotonic() >= deadline:
                        service.stop()
                        raise RuntimeError("Scheduler service did not become ready")
                    time.sleep(0.1)
                self._scheduler_service = service
            self._scheduler_client = client
            return client

    def _scheduler_service_is_alive(self, client) -> bool:
        """Check heartbeat liveness, falling back to live in-process thread state."""
        if client.scheduler_service_active():
            return True
        service = self._scheduler_service
        if service is None:
            return False
        thread = getattr(service, "_thread", None)
        stop_event = getattr(service, "_stop_event", None)
        return bool(
            thread is not None
            and thread.is_alive()
            and (stop_event is None or not stop_event.is_set())
        )

    def begin_speculation(self, code: str, id):
        """Start immutable task-specific CPU validation before language-model review.

        No scheduler job is submitted here. A revised review result must discard
        this attempt; the execution path will check the revised code afresh.
        """
        if self.preflight_v3_enabled:
            run_wd = self.working_dir
            safe_id = re.sub(r"[^A-Za-z0-9_-]", "_", str(id))
            source_dir = run_wd / "scheduler_sources" / safe_id / "pre_review"
            source_dir.mkdir(parents=True, exist_ok=True)
            if os.environ.get("LIGHTNING_CANDIDATE_RUNNER_SOCKET", "").strip():
                _link_candidate_input(source_dir, run_wd)
                for _sub in ("submission", "working"):
                    _sub_dir = source_dir / _sub
                    _sub_dir.mkdir(exist_ok=True)
                    _sub_dir.chmod(stat.S_IMODE(_sub_dir.lstat().st_mode) | 0o070)
            source = source_dir / "runfile.py"
            transformed = self.isolate_submission_path(code, id)
            transformed = self.isolate_model_path(transformed, id)
            source.write_text(transformed, encoding="utf-8")
            handle = self._submit_v3_preflight(transformed, id, source, run_wd)
            if not handle.initial_decision.get("admission_allowed"):
                handle.cancel("initial_rejected")
                self._write_v3_decision(
                    run_wd=run_wd,
                    node_id=id,
                    decision=handle.initial_decision,
                    execution_status="not_started",
                )
                return False
            return handle
        if not (
            self.scheduler_enabled and self.preflight_check is not None
            and os.environ.get("LIGHTNING_PREFLIGHT_SPECULATIVE") == "1"
            and os.environ.get("LIGHTNING_PREFLIGHT_STAGED_IMAGE", "").strip()
        ):
            return None
        from Preflight_checker.plugin import (
            SpeculativeReviewAttempt, staged_spec_from_environment,
        )
        run_wd = self.working_dir
        safe_id = re.sub(r"[^A-Za-z0-9_-]", "_", str(id))
        source_dir = run_wd / "scheduler_sources" / safe_id / "pre_review"
        source_dir.mkdir(parents=True, exist_ok=True)
        if os.environ.get("LIGHTNING_CANDIDATE_RUNNER_SOCKET", "").strip():
            _link_candidate_input(source_dir, run_wd)
        source = source_dir / "runfile.py"
        transformed = self.isolate_submission_path(code, id)
        transformed = self.isolate_model_path(transformed, id)
        source.write_text(transformed, encoding="utf-8")
        report = self.preflight_check(
            transformed, filename=str(source), execution_timeout_seconds=self.timeout,
            working_directory=run_wd,
        )
        if not report["admitted"]:
            return False  # Source gate blocks review and scheduler admission.
        data_dir = Path(str(getattr(self.cfg, "data_dir", "")))
        task_dir = (
            data_dir.parent.parent.name if data_dir.name == "public" and data_dir.parent.name == "prepared"
            else data_dir.parent.name if data_dir.name == "public"
            else data_dir.name
        )
        if task_dir == "petfinder-pawpularity-score":
            from engine.staged_petfinder import prepare_petfinder_manifest

            manifest = prepare_petfinder_manifest(source, str(id), data_dir, run_wd)
        elif task_dir == "cassava-leaf-disease-classification":
            from engine.staged_cassava import prepare_cassava_manifest

            manifest = prepare_cassava_manifest(source, str(id), data_dir, run_wd)
        elif task_dir == "uw-madison-gi-tract-image-segmentation":
            from engine.staged_uw_madison import prepare_uw_madison_manifest

            manifest = prepare_uw_madison_manifest(source, str(id), data_dir, run_wd)
        elif task_dir == "google-quest-challenge":
            from engine.staged_quest import prepare_quest_manifest

            manifest = prepare_quest_manifest(source, str(id), data_dir, run_wd)
        else:
            return None
        if manifest is None:
            return None
        staged = staged_spec_from_environment(manifest, run_wd, source)
        return SpeculativeReviewAttempt(
            transformed, workspace=run_wd, node_id=str(id), staged=staged,
            execution_timeout_seconds=self.timeout, static_report=report,
        )

    def _inspect_predictor_advisory(
        self, code: str, node_id: str, working_dir: Path,
    ) -> tuple[dict | None, str | None]:
        from localml_scheduler.adapters.perfseer_candidate import (
            CandidatePredictor, PredictionUnavailable, PredictionUnsupportedCandidate,
        )

        # The legacy predictor owns a mutable model and per-shape cache, so
        # serialize its CPU capture across concurrently generated candidates.
        with self._predictor_hint_lock:
            if self._predictor is None:
                self._predictor = CandidatePredictor(working_dir)
            try:
                return self._predictor.inspect_candidate(code, node_id), None
            except PredictionUnsupportedCandidate as exc:
                return None, str(exc)[:1000]
            except PredictionUnavailable as exc:
                logger.warning(
                    "Predictor unavailable for node %s; using exclusive scheduler fallback: %s",
                    node_id, exc,
                )
                return None, str(exc)[:1000]
            except (SyntaxError, ValueError, RuntimeError) as exc:
                logger.warning(
                    "Predictor cannot score node %s; preserving candidate execution: %s",
                    node_id, exc,
                )
                return None, f"{type(exc).__name__}: {exc}"[:1000]

    def prepare_predictor_advisory(self, code: str, node_id: str) -> None:
        """Keep legacy CPU capture out of the decoupled execution pool."""
        if not self.predictor_enabled:
            return
        result = self._inspect_predictor_advisory(code, str(node_id), self.working_dir)
        with self._predictor_hint_lock:
            self._prepared_predictor_hints[str(node_id)] = result

    def _consume_predictor_advisory(
        self, code: str, node_id: str, working_dir: Path,
    ) -> tuple[dict | None, str | None]:
        with self._predictor_hint_lock:
            prepared = self._prepared_predictor_hints.pop(str(node_id), None)
        return prepared if prepared is not None else self._inspect_predictor_advisory(
            code, str(node_id), working_dir,
        )

    def _inspect_a10g_advisory(self, code: str, node_id: str) -> tuple[dict | None, str | None]:
        from localml_scheduler.adapters.a10g_student_candidate import A10GStudentCandidatePredictor
        from localml_scheduler.adapters.perfseer_candidate import (
            PredictionUnavailable, PredictionUnsupportedCandidate,
        )

        with self._a10g_hint_lock:
            if self._a10g_predictor is None:
                self._a10g_predictor = A10GStudentCandidatePredictor(self.working_dir)
            predictor = self._a10g_predictor
        try:
            return predictor.inspect_candidate(code, node_id), None
        except PredictionUnsupportedCandidate as exc:
            return None, str(exc)[:1000]
        except PredictionUnavailable as exc:
            logger.warning("A10G student unavailable for node %s: %s", node_id, exc)
            return None, str(exc)[:1000]
        except (SyntaxError, ValueError, RuntimeError) as exc:
            logger.warning("A10G student cannot score node %s: %s", node_id, exc)
            return None, f"{type(exc).__name__}: {exc}"[:1000]

    def prepare_a10g_advisory(self, code: str, node_id: str) -> None:
        """Run the bounded CPU-only probe on a producer, before GPU dispatch."""
        if not (self.predictor_enabled and os.environ.get("LIGHTNING_A10G_STUDENT_ADVISORY") == "1"):
            return
        result = self._inspect_a10g_advisory(code, node_id)
        with self._a10g_hint_lock:
            self._prepared_a10g_hints[str(node_id)] = result

    def _consume_a10g_advisory(self, code: str, node_id: str) -> tuple[dict | None, str | None]:
        with self._a10g_hint_lock:
            prepared = self._prepared_a10g_hints.pop(str(node_id), None)
        return prepared if prepared is not None else self._inspect_a10g_advisory(code, str(node_id))

    def _run_scheduler_job(self, *, code: str, id, working_dir: str | None,
                           static_report: dict | None = None, review_attempt=None):
        import localml_scheduler.adapters.mlevolve as _mlevolve_adapter

        build_mlevolve_job = _mlevolve_adapter.build_mlevolve_job
        uw_opaque_risk_reservation_metadata = getattr(
            _mlevolve_adapter, "uw_opaque_risk_reservation_metadata", lambda *_a, **_kw: {}
        )
        from localml_scheduler.adapters.perfseer_candidate import (
            extract_timm_backbones,
            prediction_resource_requirements,
        )
        from localml_scheduler.adapters.candidate_runtime_calibration import CandidateRuntimeCalibrator

        run_wd = Path(working_dir).resolve() if working_dir is not None else self.working_dir
        candidate_socket = os.environ.get("LIGHTNING_CANDIDATE_RUNNER_SOCKET", "").strip()
        candidate_run_root = os.environ.get("LIGHTNING_CANDIDATE_RUN_ROOT", "").strip()
        if bool(candidate_socket) != bool(candidate_run_root):
            raise RuntimeError("candidate runner socket and run root must be configured together")
        if (
            self.preflight_check is not None
            and os.environ.get("LIGHTNING_PREFLIGHT_SPECULATIVE") == "1"
            and os.environ.get("LIGHTNING_PREFLIGHT_STAGED_IMAGE", "").strip()
            and not candidate_socket
        ):
            raise RuntimeError("staged scheduler requires a candidate runner socket")
        if candidate_socket:
            run_wd.relative_to(Path(candidate_run_root).resolve(strict=True))
        prediction = None
        prediction_error = None
        a10g_advisory = None
        a10g_prediction_error = None
        if self.predictor_enabled:
            prediction, prediction_error = self._consume_predictor_advisory(
                code, str(id), run_wd,
            )
            if os.environ.get("LIGHTNING_A10G_STUDENT_ADVISORY") == "1":
                a10g_advisory, a10g_prediction_error = self._consume_a10g_advisory(
                    code, str(id),
                )
        runtime_estimate = None
        calibration_path = os.environ.get("LIGHTNING_PERFSEER_CALIBRATION_PATH")
        if prediction is not None and calibration_path:
            calibrator = CandidateRuntimeCalibrator(
                Path(calibration_path),
                task_key=_task_key_from_data_dir(self.cfg.data_dir),
                hardware_key=os.environ.get("MLEVOLVE_HWKG_HARDWARE_ID", ""),
                pretrained_artifact=self._predictor.artifact,
                agent_key="mlevolve",
            )
            runtime_estimate = calibrator.estimate(code, prediction)
        predicted_resources = prediction_resource_requirements(prediction) if prediction else None
        if prediction is not None and self._peak_calibrator is not None:
            predicted_resources = self._peak_calibrator.estimate(
                prediction, extract_timm_backbones(code),
            )
        safe_id = re.sub(r"[^A-Za-z0-9_-]", "_", str(id))
        source_dir = run_wd / "scheduler_sources"
        staged_enabled = (
            self.preflight_check is not None
            and os.environ.get("LIGHTNING_PREFLIGHT_SPECULATIVE") == "1"
            and bool(os.environ.get("LIGHTNING_PREFLIGHT_STAGED_IMAGE", "").strip())
        )
        per_node_source = (
            staged_enabled
            or self.preflight_v3_enabled
            or os.environ.get("LIGHTNING_CANDIDATE_NODE_DIRECTORY") == "1"
        )
        if per_node_source:
            source_dir = source_dir / safe_id
            if review_attempt is not None:
                source_dir = source_dir / "pre_review"
        result_dir = run_wd / "scheduler_results"
        source_dir.mkdir(parents=True, exist_ok=True)
        result_dir.mkdir(parents=True, exist_ok=True)
        if candidate_socket:
            source_stat = source_dir.lstat()
            if (not stat.S_ISDIR(source_stat.st_mode)
                    or source_stat.st_uid != os.geteuid()
                    or source_stat.st_gid not in {1000, os.getegid()}):
                raise RuntimeError("candidate source directory has an unsafe owner or type")
            source_dir.chmod(stat.S_IMODE(source_stat.st_mode) | 0o070)
            _link_candidate_input(source_dir, run_wd)
            for _sub in ("submission", "working"):
                _sub_dir = source_dir / _sub
                _sub_dir.mkdir(exist_ok=True)
                _sub_dir.chmod(stat.S_IMODE(_sub_dir.lstat().st_mode) | 0o070)
        source = source_dir / ("runfile.py" if per_node_source else f"runfile_{safe_id}.py")
        result_path = result_dir / f"result_{safe_id}.json"
        code = self.isolate_submission_path(code, id)
        transformed = self.isolate_model_path(code, id)
        transformed_sha = hashlib.sha256(transformed.encode("utf-8")).hexdigest()
        v3_handle = None
        if review_attempt is not None and source.is_file() and source.read_text(encoding="utf-8") == transformed:
            if self.preflight_v3_enabled and getattr(review_attempt, "source_sha256", None) != transformed_sha:
                review_attempt.discard()
                review_attempt = None
            elif self.preflight_v3_enabled:
                v3_handle = review_attempt
        else:
            if review_attempt is not None:
                review_attempt.discard()
                review_attempt = None
            source.write_text(transformed, encoding="utf-8")
        if self.preflight_v3_enabled:
            if v3_handle is None:
                v3_handle = self._submit_v3_preflight(transformed, id, source, run_wd)
            v3_cur = v3_handle.poll()
            if not v3_cur.get("admission_allowed"):
                v3_handle.cancel("initial_rejected")
                decision_path = self._write_v3_decision(
                    run_wd=run_wd,
                    node_id=id,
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
        staged_manifest = None
        if staged_enabled and self.preflight_check is not None:
            code = source.read_text(encoding="utf-8")
            memory_limit_text = os.environ.get("LIGHTNING_CANDIDATE_MEMORY_LIMIT_GIB", "").strip()
            candidate_memory_limit_bytes = None
            if memory_limit_text:
                if not memory_limit_text.isdecimal() or int(memory_limit_text) <= 0:
                    raise ValueError("LIGHTNING_CANDIDATE_MEMORY_LIMIT_GIB must be positive")
                candidate_memory_limit_bytes = int(memory_limit_text) * 1024**3
            static_report = self.preflight_check(
                code, filename=str(source), execution_timeout_seconds=self.timeout,
                working_directory=run_wd,
                candidate_memory_limit_bytes=candidate_memory_limit_bytes,
            )
            if not static_report["admitted"]:
                report_path = run_wd / "preflight" / str(id) / "report.json"
                report_path.parent.mkdir(parents=True, exist_ok=True)
                report_path.write_text(json.dumps(static_report, indent=2) + "\n", encoding="utf-8")
                return ExecutionResult(
                    term_out=[f"Preflight rejected transformed candidate; report: {report_path}"],
                    exec_time=0.0, exc_type="PreflightRejected",
                    exc_info={"report_path": str(report_path), "scheduler_started": False},
                    exc_stack=[],
                )
            data_dir = Path(str(getattr(self.cfg, "data_dir", "")))
            task_dir = (
                data_dir.parent.parent.name if data_dir.name == "public" and data_dir.parent.name == "prepared"
                else data_dir.parent.name if data_dir.name == "public"
                else data_dir.name
            )
            if task_dir == "petfinder-pawpularity-score":
                from engine.staged_petfinder import prepare_petfinder_manifest

                staged_manifest = (
                    source.parent / "preflight.yaml"
                    if review_attempt is not None else
                    prepare_petfinder_manifest(source, str(id), data_dir, run_wd)
                )
            elif task_dir == "cassava-leaf-disease-classification":
                from engine.staged_cassava import prepare_cassava_manifest

                staged_manifest = (
                    source.parent / "preflight.yaml"
                    if review_attempt is not None else
                    prepare_cassava_manifest(source, str(id), data_dir, run_wd)
                )
            elif task_dir == "uw-madison-gi-tract-image-segmentation":
                from engine.staged_uw_madison import prepare_uw_madison_manifest

                staged_manifest = (
                    source.parent / "preflight.yaml"
                    if review_attempt is not None else
                    prepare_uw_madison_manifest(source, str(id), data_dir, run_wd)
                )
            elif task_dir == "google-quest-challenge":
                from engine.staged_quest import prepare_quest_manifest

                staged_manifest = (
                    source.parent / "preflight.yaml"
                    if review_attempt is not None else
                    prepare_quest_manifest(source, str(id), data_dir, run_wd)
                )
        elif (
            self.preflight_check is None
            and os.environ.get("LIGHTNING_PREFLIGHT_MATCH_FIXTURE") == "1"
        ):
            if not per_node_source:
                raise RuntimeError("paired-control fixture requires per-node source directories")
            data_dir = Path(str(getattr(self.cfg, "data_dir", "")))
            if _task_key_from_data_dir(data_dir) == "petfinder-pawpularity-score":
                from engine.staged_petfinder import prepare_petfinder_manifest

                prepare_petfinder_manifest(source, str(id), data_dir, run_wd)
            elif _task_key_from_data_dir(data_dir) == "google-quest-challenge":
                from engine.staged_quest import prepare_quest_manifest

                prepare_quest_manifest(source, str(id), data_dir, run_wd)
        if (candidate_socket and os.environ.get("LIGHTNING_V511_CAMPAIGN_ID")
                and os.environ.get("LIGHTNING_DIRECT_FIRST_THREE", "1") == "1"):
            raise RuntimeError("v5.1.1 campaign cannot bypass scheduler admission with direct candidates")
        if candidate_socket and os.environ.get("LIGHTNING_DIRECT_FIRST_THREE", "1") == "1":
            direct_result = self._try_direct_candidate(
                node_id=str(id), run_wd=run_wd, source=source,
                result_path=result_path, static_report=static_report,
                staged_manifest=staged_manifest, predicted_resources=predicted_resources,
                candidate_socket=candidate_socket, candidate_run_root=candidate_run_root,
                review_attempt=review_attempt,
            )
            if direct_result is not None:
                return direct_result
        client = self._ensure_scheduler_client()
        v511_declared_metadata = None
        if os.environ.get("LIGHTNING_V511_PAIRED_TRAINING_EVIDENCE") == "1":
            from localml_scheduler.adapters.v511_declared_workload import declared_workload_metadata

            v511_declared_metadata = declared_workload_metadata(source)
            if v511_declared_metadata and candidate_socket and candidate_run_root:
                try:
                    from localml_scheduler.adapters.v511_loader_contract import extract_loader_contract
                    from localml_scheduler.execution.candidate_runner_service import request_loader_probe

                    if extract_loader_contract(source.read_text(encoding="utf-8")) is not None:
                        relative_source = source.resolve(strict=True).relative_to(
                            Path(candidate_run_root).resolve(strict=True)
                        )
                        receipt = request_loader_probe(
                            Path(candidate_socket), str(relative_source),
                            v511_declared_metadata["v511_declared_source_sha256"],
                        )
                        steps = receipt["steps_per_epoch"]
                        epochs = v511_declared_metadata["runtime_planned_epochs"]
                        v511_declared_metadata.update(
                            runtime_steps_per_epoch=steps,
                            runtime_total_optimizer_updates=epochs * steps,
                            v511_cpu_loader_receipt=receipt,
                        )
                        v511_declared_metadata["perfseer_model"]["steps_per_epoch"] = steps
                except (OSError, ValueError, RuntimeError, KeyError, TimeoutError) as error:
                    logger.warning("v5.1.1 queued loader probe abstained: %s", type(error).__name__)
        job = build_mlevolve_job(
            workflow_id=str(getattr(self.cfg, "exp_name", "mlevolve")),
            baseline_model_id=f"mlevolve:{safe_id}",
            baseline_model_path=str(source),
            runner_target="localml_scheduler.adapters.mlevolve_runner:run_mlevolve_script_job",
            runner_kwargs={
                "script_path": str(source),
                "working_dir": str(run_wd),
                "result_path": str(result_path),
                "timeout": self.timeout,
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
            task_type="mlevolve_candidate",
            packing_eligible=(False if (v3_handle is not None and not v3_handle.requires_gpu) else True),
            max_epochs=(v511_declared_metadata["runtime_planned_epochs"]
                        if v511_declared_metadata else
                        runtime_estimate.training_epochs if runtime_estimate else None),
            resource_requirements=predicted_resources,
            metadata={
                "node_id": str(id),
                **({"requires_gpu": False} if (v3_handle is not None and not v3_handle.requires_gpu) else {}),
                "supports_checkpoint_resume": False,
                "candidate_wall_timeout_seconds": self.timeout,
                **(v511_declared_metadata or {}),
                **uw_opaque_risk_reservation_metadata(
                    _task_key_from_data_dir(getattr(self.cfg, "data_dir", "")),
                    os.environ.get("LIGHTNING_UW_OPAQUE_VRAM_RISK_MB", ""),
                ),
                **({"perfseer_peak_transfer_scope": self._peak_calibrator.transfer_scope}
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
                         if self._peak_calibrator is not None
                         and self._peak_calibrator.transfer_scope
                         == "experimental_a10_backbone_proxy_pilot"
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
            submitted = client.submit(job)
            late_handled = False
            late_decision = None
            late_raced_with_gpu = False
            cancel_requested = False
            try:
                while True:
                    state = client.inspect(submitted.job_id)
                    if state is None:
                        raise RuntimeError(f"Scheduler lost MLEvolve job {submitted.job_id}")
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
                        raise RuntimeError("Scheduler service stopped while MLEvolve job was queued")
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
                decision_path = self._write_v3_decision(
                    run_wd=run_wd,
                    node_id=id,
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
                    _publish_candidate_submission(source.parent, run_wd, safe_id)
                    if os.environ.get("LIGHTNING_V511_CAMPAIGN_ID"):
                        try:
                            from hashlib import sha256
                            from localml_scheduler.adapters.v511_feedback_receipt import (
                                feedback_receipt_path, write_feedback_receipt,
                            )

                            if result.get("v511_source_sha256") != sha256(source.read_bytes()).hexdigest():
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
                if self._preflight_v3 is not None:
                    self._preflight_v3.release_handle(str(id), v3_handle.source_sha256)
        from Preflight_checker.plugin import submit_with_speculation

        submitted, preflight_decision = submit_with_speculation(
            client, job, code, source, run_wd, str(id), static_report,
            execution_timeout_seconds=self.timeout,
            staged_manifest=staged_manifest,
            review_attempt=review_attempt,
        )
        if submitted is None:
            if preflight_decision is not None and preflight_decision["status"] in {
                "staged_static_rejected", "staged_contract_missing", "staged_rejected",
            }:
                feedback = [
                    "Staged preflight rejected candidate before scheduling: "
                    f"{preflight_decision['status']}"
                ]
                if (preflight_decision["status"] == "staged_contract_missing"
                        and preflight_decision.get("reason") == "missing_manifest"):
                    feedback.append(
                        "No safe two-epoch manifest could be built. Make CandidateAdapter "
                        "use the same literal image size as the actual training path; "
                        "do not hard-code a separate adapter size when training resizes dynamically."
                    )
                return ExecutionResult(
                    term_out=feedback,
                    exec_time=0.0, exc_type="PreflightRejected",
                    exc_info={"report_path": str(run_wd / "preflight" / str(id) / "decision.json"),
                              "scheduler_started": False},
                    exc_stack=[],
                )
            raise RuntimeError(f"Staged preflight did not submit candidate {id}: {preflight_decision}")
        while True:
            state = client.inspect(submitted.job_id)
            if state is None:
                raise RuntimeError(f"Scheduler lost MLEvolve job {submitted.job_id}")
            if state.status.value in {"COMPLETED", "FAILED", "CANCELLED"}:
                break
            if not self._scheduler_service_is_alive(client):
                raise RuntimeError("Scheduler service stopped while MLEvolve job was queued")
            time.sleep(0.5)
        if preflight_decision is not None and preflight_decision["status"] in {"probe_rejected", "staged_rejected"}:
            started = bool(getattr(state, "started_at", None))
            staged = preflight_decision["status"] == "staged_rejected"
            return ExecutionResult(
                term_out=[f"Preflight rejected candidate: {preflight_decision!r}"],
                exec_time=0.0,
                exc_type=("StagedPreflightFailed" if staged else "CPUProbeFailed") if started else "PreflightRejected",
                exc_info={"report_path": str(run_wd / "preflight" / str(id) / ("decision.json" if staged else "report.json")),
                          "scheduler_job_id": submitted.job_id, "scheduler_started": started},
                exc_stack=[],
            )
        if not result_path.exists():
            if state.status.value == "FAILED" and bool(getattr(state, "started_at", None)):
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
            _publish_candidate_submission(source.parent, run_wd, safe_id)
            if os.environ.get("LIGHTNING_V511_CAMPAIGN_ID"):
                try:
                    from hashlib import sha256
                    from localml_scheduler.adapters.v511_feedback_receipt import (
                        feedback_receipt_path, write_feedback_receipt,
                    )

                    if result.get("v511_source_sha256") != sha256(source.read_bytes()).hexdigest():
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

    def _try_direct_candidate(
        self, *, node_id: str, run_wd: Path, source: Path, result_path: Path,
        static_report: dict | None, staged_manifest: Path | None,
        predicted_resources, candidate_socket: str, candidate_run_root: str,
        review_attempt=None,
    ):
        """Run a reserved candidate directly; only a fourth slot reaches scheduler."""
        from localml_scheduler.execution.direct_admission import SharedDirectAdmission
        from localml_scheduler.execution.direct_campaign import run_prepared_direct
        from Preflight_checker.plugin import (
            immutable_candidate_staged_spec, staged_spec_from_environment,
        )

        if static_report is None or static_report.get("admitted") is not True:
            raise RuntimeError("direct route requires the successful static check")
        if staged_manifest is None:
            raise RuntimeError("direct route requires a staged CPU manifest")
        budget_text = os.environ.get("LIGHTNING_DIRECT_MEMORY_BUDGET_MB", "").strip()
        fallback_text = os.environ.get("LIGHTNING_DIRECT_FALLBACK_PEAK_MB", "").strip()
        if not budget_text or not fallback_text:
            raise RuntimeError("direct route requires verified memory budget and fallback peak")
        budget = float(budget_text)
        fallback_peak = float(fallback_text)
        estimated_peak = getattr(predicted_resources, "estimated_vram_mb", None)
        peak_mb = max(fallback_peak, float(estimated_peak)) if estimated_peak is not None else fallback_peak
        admission = SharedDirectAdmission(
            Path(candidate_run_root) / "direct_admission.sqlite",
            memory_budget_mb=budget, direct_slots=self.max_parallel_run,
        )
        staged_factory = (
            immutable_candidate_staged_spec
            if _task_key_from_data_dir(getattr(self.cfg, "data_dir", ""))
            in {"cassava-leaf-disease-classification",
                "uw-madison-gi-tract-image-segmentation"}
            else staged_spec_from_environment
        )
        staged = staged_factory(staged_manifest, run_wd, source)
        decision, payload = run_prepared_direct(
            admission, node_id, peak_mb, source, Path(candidate_run_root),
            run_wd, Path(candidate_socket), self.timeout, static_report, staged,
            review_attempt=review_attempt,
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
                          "report_path": str(run_wd / "preflight" / node_id / "decision.json"),
                          "preflight_status": preflight_decision.get("status")},
                exc_stack=[],
            )
            _publish_candidate_submission(source.parent, run_wd, node_id)
        result_path.write_text(json.dumps({
            "term_out": result.term_out, "exec_time": result.exec_time,
            "exc_type": result.exc_type, "exc_info": result.exc_info,
            "exc_stack": result.exc_stack,
        }, sort_keys=True) + "\n", encoding="utf-8")
        return result

    def run(self, code: str, id, reset_session=True, working_dir: str | None = None,
            preflight_attempt=None, *, cancel_requested=None, on_started=None):
        """
        Execute the provided Python command in a subprocess and return its output.

        Parameters:
            code: Python code to execute.
            reset_session: Reserved for future use.
            working_dir: Optional per-run working directory.

        Returns:
            ExecutionResult: output, exec_time, exc_type, exc_info, exc_stack.
        """
        if os.environ.get("LIGHTNING_V511_PAIRED_TRAINING_EVIDENCE") == "1":
            from utils.paired_training_gate import missing_paired_evidence

            missing = missing_paired_evidence(code)
            if missing:
                if preflight_attempt is not None:
                    preflight_attempt.discard_if_pending()
                return ExecutionResult(
                    term_out=["Paired training evidence missing: " + ", ".join(missing)],
                    exec_time=0.0,
                    exc_type="PreflightRejected",
                    exc_info={"scheduler_started": False, "missing_paired_evidence": list(missing)},
                    exc_stack=[],
                )
        report = None
        if self.preflight_check is not None:
            run_wd = Path(working_dir).resolve() if working_dir is not None else self.working_dir
            report = self.preflight_check(
                code,
                filename=f"mlevolve-node-{id}.py",
                execution_timeout_seconds=self.timeout,
                working_directory=run_wd,
            )
            report_dir = run_wd / "preflight" / str(id)
            report_dir.mkdir(parents=True, exist_ok=True)
            report_path = report_dir / "report.json"
            report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            if not report["admitted"]:
                if preflight_attempt is not None:
                    preflight_attempt.discard()
                return ExecutionResult(
                    term_out=[f"Preflight rejected candidate; report: {report_path}",
                              *(item["message"] for item in report["diagnostics"])],
                    exec_time=0.0,
                    exc_type="PreflightRejected",
                    exc_info={"report_path": str(report_path)},
                    exc_stack=[],
                )
        if self.scheduler_enabled:
            if cancel_requested is not None or on_started is not None:
                raise ValueError("direct cancellation callback requires the socket runner")
            if report is not None or self.preflight_v3_enabled:
                return self._run_scheduler_job(code=code, id=id, working_dir=working_dir,
                                               static_report=report,
                                               review_attempt=preflight_attempt)
            return self._run_scheduler_job(code=code, id=id, working_dir=working_dir)
        v3_handle = None
        if self.preflight_v3_enabled:
            run_wd = Path(working_dir).resolve() if working_dir is not None else self.working_dir
            safe_id = re.sub(r"[^A-Za-z0-9_-]", "_", str(id))
            transformed = self.isolate_model_path(self.isolate_submission_path(code, id), id)
            transformed_sha = hashlib.sha256(transformed.encode("utf-8")).hexdigest()
            if (
                preflight_attempt is not None
                and getattr(preflight_attempt, "source_sha256", None) == transformed_sha
            ):
                v3_handle = preflight_attempt
            else:
                if preflight_attempt is not None:
                    preflight_attempt.discard()
                src_dir = run_wd / "scheduler_sources" / safe_id
                src_dir.mkdir(parents=True, exist_ok=True)
                src_path = src_dir / "runfile.py"
                src_path.write_text(transformed, encoding="utf-8")
                v3_handle = self._submit_v3_preflight(transformed, id, src_path, run_wd)
            v3_cur = v3_handle.poll()
            if not v3_cur.get("admission_allowed"):
                v3_handle.cancel("initial_rejected")
                decision_path = self._write_v3_decision(
                    run_wd=run_wd,
                    node_id=id,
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
                        "report_path": str(decision_path),
                    },
                    exc_stack=[],
                )
        execution_lock = (
            self._gpu_execution_lock
            if self._serialize_gpu_execution
            else nullcontext()
        )
        with execution_lock:
            self._write_baseline_event("candidate_started", id)
            try:
                result = self._run_subprocess(code=code, id=id, working_dir=working_dir,
                                              **({"cancel_requested": cancel_requested} if cancel_requested is not None else {}),
                                              **({"on_started": on_started} if on_started is not None else {}))
            except BaseException as error:
                if v3_handle is not None:
                    v3_handle.cancel("execution_finished")
                    if self._preflight_v3 is not None:
                        self._preflight_v3.release_handle(str(id), v3_handle.source_sha256)
                self._write_baseline_event("candidate_failed", id, type(error).__name__)
                raise
            if v3_handle is not None:
                v3_handle.cancel("execution_finished")
                final_decision = v3_handle.poll()
                if self._preflight_v3 is not None:
                    self._preflight_v3.release_handle(str(id), v3_handle.source_sha256)
                run_wd = Path(working_dir).resolve() if working_dir is not None else self.working_dir
                exec_status = "failed" if result.exc_type else "completed"
                decision_path = self._write_v3_decision(
                    run_wd=run_wd,
                    node_id=id,
                    decision=final_decision,
                    execution_status=exec_status,
                )
                merged_info = dict(result.exc_info or {})
                merged_info.update({
                    "checker_status": final_decision.get("checker_status"),
                    "admission_allowed": bool(final_decision.get("admission_allowed")),
                    "provisional": bool(final_decision.get("provisional")),
                    "execution_status": exec_status,
                    "report_path": str(decision_path),
                })
                result.exc_info = merged_info
            self._write_baseline_event("candidate_finished", id, result.exc_type)
            return result

    def _write_baseline_event(self, event_type: str, node_id, exc_type=None) -> None:
        if self._baseline_events_file is None:
            return
        record = {
            "event_type": event_type,
            "node_id": str(node_id),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        if exc_type is not None:
            record["exc_type"] = exc_type
        with self._trace_lock:
            self._baseline_events_file.parent.mkdir(parents=True, exist_ok=True)
            with self._baseline_events_file.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, sort_keys=True) + "\n")

    def _run_subprocess(self, code: str, id, working_dir: str | None = None, *, cancel_requested=None, on_started=None):
        """
        Execute code via subprocess (avoids CUDA fork issues).
        Aligned with multiprocessing mode for consistency.
        """
        logger.info("REPL is executing code via subprocess")
        logger.info(f"Current running process: {self.current_parallel_run}")
        process_id = None
        candidate_socket = os.environ.get("LIGHTNING_CANDIDATE_RUNNER_SOCKET")
        if (cancel_requested is not None or on_started is not None) and not candidate_socket:
            raise ValueError("cancellation callback requires the socket runner")

        with self.lock:
            for idx in range(self.max_parallel_run):
                if self.status_map[idx] == 0:
                    self.status_map[idx] = 1
                    self.current_parallel_run += 1
                    process_id = idx
                    logger.info(f"Assigned process_id: {process_id}")
                    break
                elif idx == self.max_parallel_run - 1:
                    logger.info("reach max process parallel number")
                    raise ValueError("reach max process parallel number")

        start_time = time.time()
        runfile_path = None
        runfile_created = False
        proc = None

        try:
            avail_cpus = sorted(os.sched_getaffinity(0))
            allocated_cpus = avail_cpus[:self.cpu_number]
            if not allocated_cpus:
                raise RuntimeError("No CPUs are available to the candidate process")
            if len(allocated_cpus) < self.max_parallel_run:
                # Slots are an upper bound, not a claim of dedicated CPU cores.
                # Let the operating system share the actual allocation fairly.
                cpu_set = set(allocated_cpus)
            else:
                cpu_number_per_session = max(1, len(allocated_cpus) // self.max_parallel_run)
                start = process_id * cpu_number_per_session
                cpu_set = set(allocated_cpus[start:start + cpu_number_per_session])
            logger.info(f"has set process_id:{process_id} to use cpu: {cpu_set}")
            pre_code = "import os\nos.sched_setaffinity(0, {cpu_set})\n".format(cpu_set=cpu_set)

            code = self.isolate_submission_path(code=code, _id=id)
            code = self.isolate_model_path(code=code, _id=id)
            code = pre_code + code

            # decide runfile location and cwd
            run_wd = Path(working_dir).resolve() if working_dir is not None else self.working_dir
            if candidate_socket:
                run_root = Path(os.environ["LIGHTNING_CANDIDATE_RUN_ROOT"]).resolve(strict=True)
                run_wd.relative_to(run_root)
            runfile_path = run_wd / self.agent_file_name[process_id]
            run_wd.mkdir(parents=True, exist_ok=True)
            if candidate_socket:
                from localml_scheduler.execution.candidate_runner_service import prepare_candidate_workspace

                prepare_candidate_workspace(run_wd)
                descriptor = os.open(
                    runfile_path,
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                    0o660,
                )
                runfile_created = True
                with os.fdopen(descriptor, "w") as stream:
                    stream.write(code)
            else:
                with open(runfile_path, "w") as stream:
                    stream.write(code)

            if candidate_socket:
                from localml_scheduler.execution.candidate_runner_service import archive_candidate_source, submit_candidate

                archive_candidate_source(run_wd, str(id), code)
                relative_script = runfile_path.relative_to(run_root)
                isolated = submit_candidate(
                    Path(candidate_socket), str(id), str(relative_script),
                    timeout_seconds=self.timeout,
                    queue_wait_seconds=self._candidate_queue_wait_seconds(),
                    **({"cancel_requested": cancel_requested} if cancel_requested is not None else {}),
                    **({"on_started": on_started} if on_started is not None else {}),
                )
                output = (isolated.stdout + isolated.stderr).splitlines(keepends=True)
                if not output:
                    output = [""]
                if output[-1] and not output[-1].endswith("\n"):
                    output.append("\n")
                exc_type = (
                    "CandidateCancelled" if isolated.cancelled else
                    "TimeoutError" if isolated.timed_out else
                    "RuntimeError" if isolated.exit_code != 0 else None
                )
                if isolated.timed_out:
                    output.append(
                        f"Execution time: TimeoutError: Execution exceeded the time limit of {humanize.naturaldelta(self.timeout)}"
                    )
                else:
                    output.append(
                        f"Execution time: {humanize.naturaldelta(isolated.elapsed_seconds)} seconds "
                        f"(time limit is {humanize.naturaldelta(self.timeout)})."
                    )
                if run_wd != self.working_dir:
                    _publish_candidate_submission(run_wd, self.working_dir, str(id))
                return ExecutionResult(output, isolated.elapsed_seconds, exc_type, {}, [])

            cmd = [sys.executable, str(runfile_path)]
            candidate_env = {**os.environ, "PYTHONUNBUFFERED": "1"}
            candidate_identity = {}
            if os.environ.get("LIGHTNING_HOST_CANDIDATE_ISOLATION") == "1":
                from localml_scheduler.execution.credential_env import (
                    isolated_candidate_identity, without_sensitive_environment,
                )

                candidate_identity = isolated_candidate_identity(candidate_env)
                candidate_env = without_sensitive_environment(candidate_env)
            proc = subprocess.Popen(
                cmd,
                cwd=str(run_wd),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                env=candidate_env,
                start_new_session=os.name == "posix",
                **candidate_identity,
            )
            with self._procs_lock:
                self._active_procs[process_id] = proc

            child_in_overtime = False
            exc_type = None
            exc_info = {}
            exc_stack = []
            
            try:
                stdout, stderr = proc.communicate(timeout=self.timeout)
                exec_time = time.time() - start_time
                
                if proc.returncode != 0:
                    exc_type = "RuntimeError"
                    exc_info = {}
                    exc_stack = []
                    
                    if stderr:
                        stderr_text = stderr
                        exc_patterns = [
                            ("KeyboardInterrupt", "KeyboardInterrupt"),
                            ("TimeoutError", "TimeoutError"),
                            ("CUDA", "RuntimeError"),
                            ("cuda", "RuntimeError"),
                            ("ValueError", "ValueError"),
                            ("TypeError", "TypeError"),
                            ("AttributeError", "AttributeError"),
                            ("KeyError", "KeyError"),
                            ("IndexError", "IndexError"),
                            ("FileNotFoundError", "FileNotFoundError"),
                            ("ImportError", "ImportError"),
                            ("AssertionError", "AssertionError"),
                            ("NameError", "NameError"),
                            ("RuntimeError", "RuntimeError"),
                        ]
                        
                        for pattern, exc_name in exc_patterns:
                            if pattern in stderr_text:
                                exc_type = exc_name
                                break
                        
                        stderr_lines = stderr_text.splitlines()
                        for line in stderr_lines:
                            if 'File "' in line and 'line' in line:
                                try:
                                    file_start = line.find('File "') + 6
                                    file_end = line.find('"', file_start)
                                    if file_end > file_start:
                                        filename = line[file_start:file_end]
                                        line_start = line.find('line ') + 5
                                        line_end = line.find(',', line_start)
                                        if line_end == -1:
                                            line_end = line.find('\n', line_start)
                                        if line_end == -1:
                                            line_end = len(line)
                                        line_num_str = line[line_start:line_end].strip()
                                        if line_num_str.isdigit():
                                            line_num = int(line_num_str)
                                            func_name = ""
                                            if 'in ' in line:
                                                func_start = line.find('in ') + 3
                                                func_end = line.find('\n', func_start)
                                                if func_end == -1:
                                                    func_end = len(line)
                                                func_name = line[func_start:func_end].strip()
                                            
                                            filename_short = filename.replace(str(self.working_dir / self.agent_file_name[process_id]), self.agent_file_name[process_id])
                                            filename_short = os.path.basename(filename_short)
                                            exc_stack.append((filename_short, line_num, func_name, ""))
                                except Exception:
                                    pass
                        
                        for line in reversed(stderr_lines):
                            line = line.strip()
                            if line and not line.startswith("File") and not line.startswith("Traceback"):
                                if ":" in line:
                                    parts = line.split(":", 1)
                                    if len(parts) == 2:
                                        exc_info["message"] = parts[1].strip()
                                    break
            except subprocess.TimeoutExpired:
                logger.warning("Subprocess timeout, sending SIGINT...")
                try:
                    if os.name == "posix":
                        os.killpg(proc.pid, signal.SIGINT)
                    else:
                        proc.send_signal(signal.SIGINT)
                except ProcessLookupError:
                    pass
                try:
                    stdout, stderr = proc.communicate(timeout=2)
                except subprocess.TimeoutExpired:
                    logger.warning("Subprocess failed to terminate after SIGINT, killing...")
                    try:
                        if os.name == "posix":
                            os.killpg(proc.pid, signal.SIGKILL)
                        else:
                            proc.kill()
                    except ProcessLookupError:
                        pass
                    stdout, stderr = proc.communicate(timeout=2)
                
                exec_time = time.time() - start_time
                exc_type = "TimeoutError"
                exc_info = {}
                exc_stack = []
            
            output: list[str] = []
            if stdout:
                output.extend(stdout.splitlines(keepends=True))
            if stderr:
                output.extend(stderr.splitlines(keepends=True))
            if not output:
                output = [""]
            if output and output[-1] and not output[-1].endswith("\n"):
                output.append("\n")

            if exc_type == "TimeoutError":
                output.append(
                    f"Execution time: TimeoutError: Execution exceeded the time limit of {humanize.naturaldelta(self.timeout)}"
                )
            else:
                output.append(
                    f"Execution time: {humanize.naturaldelta(exec_time)} seconds (time limit is {humanize.naturaldelta(self.timeout)})."
                )
            
            return ExecutionResult(output, exec_time, exc_type, exc_info, exc_stack)
            
        except Exception as e:
            if candidate_socket:
                raise
            logger.error(f"Error in _run_subprocess: {e}")
            error_trace = traceback.format_exc()
            logger.error(error_trace)
            
            exec_time = time.time() - start_time if start_time else 0
            return ExecutionResult(
                term_out=[f"Subprocess execution error: {str(e)}", error_trace],
                exec_time=exec_time,
                exc_type="RuntimeError",
                exc_info={"error": str(e)},
                exc_stack=[],
            )
        finally:
            if process_id is not None:
                with self._procs_lock:
                    self._active_procs.pop(process_id, None)
            if proc is not None:
                try:
                    if proc.poll() is None:
                        logger.warning(f"Subprocess {process_id} still running, terminating...")
                        proc.terminate()
                        try:
                            proc.wait(timeout=2)
                        except subprocess.TimeoutExpired:
                            logger.warning(f"Subprocess {process_id} failed to terminate, killing...")
                            proc.kill()
                            proc.wait()
                except Exception as e:
                    logger.warning(f"Error cleaning up subprocess {process_id}: {e}")
            
            try:
                if runfile_path and (not candidate_socket or runfile_created) and runfile_path.exists():
                    os.remove(runfile_path)
            except Exception as e:
                logger.warning(f"Failed to remove runfile after subprocess execution: {e}")
            
            with self.lock:
                if process_id is not None:
                    self.status_map[process_id] = 0
                    self.current_parallel_run -= 1
