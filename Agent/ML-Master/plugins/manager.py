"""Stable ML-Master hook surface for optional shared components."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re
import threading
from typing import Any, Callable


class PluginManager:
    def __init__(self, cfg: Any, *, enabled: set[str] | None = None) -> None:
        self.cfg = cfg
        self.enabled = enabled if enabled is not None else {
            item.strip().lower()
            for item in os.environ.get("LIGHTNING_PLUGINS", "").split(",")
            if item.strip()
        }
        unknown = self.enabled - {"preflight", "scheduler", "predictor", "hwkd"}
        if unknown:
            raise ValueError(f"Unknown Lightning plugins: {', '.join(sorted(unknown))}")
        self._scheduler: Any = None
        self._scheduler_init_lock = threading.Lock()
        self._preflight_v3: Any = None
        self._preflight_v3_lock = threading.Lock()
        self._predictor: Any = None
        self._a10g_predictor: Any = None
        self._predictor_init_lock = threading.Lock()
        self._prepared_lock = threading.Lock()
        self._prepared: dict[str, tuple[str, dict[str, Any]]] = {}

    def _ensure_preflight_v3(self) -> Any:
        with self._preflight_v3_lock:
            if self._preflight_v3 is not None:
                return self._preflight_v3
            from .preflight import load_preflight_v3_module

            preflight_v3 = load_preflight_v3_module()
            max_workers = int(os.environ.get("LIGHTNING_PREFLIGHT_MAX_WORKERS", "4"))
            cpu_timeout = int(os.environ.get("LIGHTNING_PREFLIGHT_CPU_TIMEOUT_SECONDS", "300"))
            reduced = os.environ.get("LIGHTNING_PREFLIGHT_REDUCED_WORKLOAD", "1") != "0"
            self._preflight_v3 = preflight_v3.PreflightV3Coordinator(
                max_workers=max_workers,
                cpu_timeout_seconds=cpu_timeout,
                reduced_workload=reduced,
            )
            return self._preflight_v3

    def enrich_task(self, description: Any) -> Any:
        if "hwkd" not in self.enabled:
            return description
        from .hwkd import HardwareKnowledgePlugin

        return HardwareKnowledgePlugin().enrich_task(description)

    def hardware_guidance(
        self,
        stage: str,
        task_description: str,
        candidate_code: str = "",
        **context: Any,
    ) -> str | None:
        if "hwkd" not in self.enabled or not os.environ.get("MLEVOLVE_HWKG_GRAPH_PATH"):
            return None
        from .hwkd import HardwareKnowledgePlugin

        return HardwareKnowledgePlugin().guidance(
            stage, task_description, candidate_code, **context
        )

    def preflight_guidance(self) -> list[str] | None:
        guidance_only = os.environ.get("LIGHTNING_PREFLIGHT_GUIDANCE_ONLY") == "1"
        if os.environ.get("LIGHTNING_PREFLIGHT_V3") == "1" and (
            guidance_only or "preflight" in self.enabled
        ):
            from .preflight import preflight_v3_guidance
            from .scheduler import _task_key_from_data_dir

            task_key = _task_key_from_data_dir(getattr(self.cfg, "data_dir", ""))
            return preflight_v3_guidance(task_key)
        if (
            (not guidance_only and (
                "preflight" not in self.enabled
                or not os.environ.get("LIGHTNING_PREFLIGHT_STAGED_IMAGE", "").strip()
            ))
        ):
            return None
        from .scheduler import _task_key_from_data_dir

        task_key = _task_key_from_data_dir(getattr(self.cfg, "data_dir", ""))
        if task_key not in {"petfinder-pawpularity-score", "seti-breakthrough-listen", "cassava-leaf-disease-classification", "uw-madison-gi-tract-image-segmentation"}:
            return None
        shared = [
            "Keep training, validation, and submission execution under if __name__ == '__main__':; import-time code must not train.",
            "Define a top-level zero-argument CandidateAdapter with instance methods build_model(self, context), build_optimizer(self, model, context), build_train_batch(self, scenario, device), build_validation_batch(self, scenario, device), training_step(self, model, batch, context), and validation_step(self, model, batch, context).",
            "The adapter must reuse the same model, optimizer, loss, transforms, and forward path as the full candidate, not a proxy. training_step returns a scalar loss tensor with gradients; do not call backward() or optimizer.step() inside it.",
        ]
        if task_key == "seti-breakthrough-listen":
            return shared + [
                "Read the four labeled real SETI spectrograms from Path(__file__).resolve().parent / 'fixture': train_labels.csv and train/<first-id-character>/<id>.npy. Use the candidate's actual preprocessing, model, optimizer, and loss. Support batch sizes 2 and 1 and two CPU fixture epochs with persistent model and optimizer state.",
                "The fixture contains two examples per class; do not load the full dataset or run training at import time. If a faithful adapter is impossible, omit it; the optional CPU check will remain inconclusive rather than claim a pass.",
            ]
        if task_key == "cassava-leaf-disease-classification":
            missing_adapter = (
                "The CPU adapter is required: a candidate without an admissible adapter will not be submitted."
                if os.environ.get("LIGHTNING_PREFLIGHT_REQUIRE_STAGED_MANIFEST") == "1"
                else "If a faithful adapter is impossible, omit it; the optional CPU check will remain inconclusive rather than claim a pass."
            )
            return shared + [
                "Read the small real labeled Cassava train.csv and train_images from Path(__file__).resolve().parent / 'fixture'; use the candidate's actual model, transforms, optimizer and classification loss. Support two CPU fixture epochs with persistent model and optimizer state.",
                "At module scope use only imports, definitions, literal constants, and passive transform construction. Do not call local functions such as set_seed() or find_base() there; move seed initialization and dataset discovery under the main guard, while the adapter resolves its two-image fixture itself.",
                "Choose a single literal IMG_SIZE matching the adapter's actual image tensors. " + missing_adapter,
            ]
        if task_key == "uw-madison-gi-tract-image-segmentation":
            missing_adapter = (
                "A candidate without a faithful adapter will not be submitted in this strict staged-preflight run."
                if os.environ.get("LIGHTNING_PREFLIGHT_REQUIRE_STAGED_MANIFEST") == "1"
                else "If a faithful adapter is impossible, omit it; the staged result is inconclusive and the GPU run may proceed after static preflight."
            )
            return shared + [
                "Define one top-level literal IMG_SIZE (32–1024) and IN_CHANNELS (1 or 3) matching the real segmentation image tensors. Keep all data discovery and training under the main guard.",
                "Read the six real public class rows for two UW-Madison target slices from Path(__file__).resolve().parent / 'fixture/train.csv'. Adjacent PNG slices are also in fixture/train/case*/case*_day*/scans/ for three-slice inputs. Decode run-length encoded masks with the same implementation used by full training, including one empty and one positive target.",
                "The adapter must return image [B,IN_CHANNELS,IMG_SIZE,IMG_SIZE] and segmentation targets with the same shape and dtype as real training for batch sizes 2 and 1, then train the same model and loss for two CPU fixture epochs with persistent state. Do not call the fixture-only adapter in the GPU main entrypoint. " + missing_adapter,
            ]
        return shared + [
            "Read the small real public Petfinder train.csv and images from Path(__file__).resolve().parent / 'fixture' for build_train_batch and build_validation_batch. Support batch sizes 2 and 1 and two CPU fixture epochs with persistent model and optimizer state.",
            "Choose a literal IMG_SIZE (or literal MODEL_CONFIG['img_size']) matching the adapter's actual image tensors. Do not mutate that size later. If a faithful adapter is impossible, omit it; the optional CPU check will remain inconclusive rather than claim a pass.",
        ]

    def predictor_generation_guidance(self) -> str | None:
        if "predictor" not in self.enabled:
            return None
        from localml_scheduler.adapters.predictor_prompt_guidance import calibration_guidance

        return calibration_guidance(os.environ.get("LIGHTNING_PERFSEER_PEAK_CALIBRATION_PATH"))

    def _predict_candidate(self, code: str, node_id: str) -> dict[str, Any]:
        handoff: dict[str, Any] = {
            "prediction": None,
            "prediction_error": None,
            "static_report": None,
        }
        if "predictor" not in self.enabled:
            return handoff

        from localml_scheduler.adapters.perfseer_candidate import (
            PredictionUnavailable, PredictionUnsupportedCandidate,
        )
        with self._predictor_init_lock:
            if self._predictor is None:
                from .predictor import PredictorPlugin

                self._predictor = PredictorPlugin(Path(self.cfg.workspace_dir))
            predictor = self._predictor
        try:
            handoff["prediction"] = predictor.inspect_candidate(code, node_id)
        except PredictionUnsupportedCandidate as exc:
            handoff["prediction_error"] = str(exc)[:1000]

        a10g_enabled = (
            "scheduler" in self.enabled
            and os.environ.get("LIGHTNING_A10G_STUDENT_ADVISORY") == "1"
        )
        if a10g_enabled:
            from localml_scheduler.adapters.a10g_student_candidate import A10GStudentCandidatePredictor

            with self._predictor_init_lock:
                if self._a10g_predictor is None:
                    self._a10g_predictor = A10GStudentCandidatePredictor(Path(self.cfg.workspace_dir))
                a10g_predictor = self._a10g_predictor
            handoff["a10g_advisory"] = None
            handoff["a10g_prediction_error"] = None
            try:
                handoff["a10g_advisory"] = a10g_predictor.inspect_candidate(code, node_id)
            except (PredictionUnavailable, PredictionUnsupportedCandidate, SyntaxError, ValueError, RuntimeError) as exc:
                handoff["a10g_prediction_error"] = f"{type(exc).__name__}: {exc}"[:1000]
        return handoff

    def prepare_candidate(self, code: str, node_id: str) -> None:
        """Compute scheduler prediction on a producer, before an execution slot."""
        if "predictor" not in self.enabled:
            return
        digest = hashlib.sha256(code.encode()).hexdigest()
        handoff = self._predict_candidate(code, node_id)
        with self._prepared_lock:
            previous = self._prepared.get(node_id)
            if previous is not None and previous[0] != digest:
                raise ValueError("Candidate ID reused with different source code")
            self._prepared[node_id] = (digest, handoff)

    def hardware_audit(self, record: dict[str, Any]) -> None:
        if "hwkd" not in self.enabled or not os.environ.get("MLEVOLVE_HWKG_GRAPH_PATH"):
            return
        from HWKD.hwkg.routing import _audit

        _audit(record)

    def execute(
        self,
        code: str,
        node_id: str,
        default_execute: Callable[[], Any],
    ) -> Any:
        static_report = None
        v3_enabled = "preflight" in self.enabled and os.environ.get("LIGHTNING_PREFLIGHT_V3") == "1"
        if "preflight" in self.enabled and not v3_enabled:
            from .preflight import PreflightPlugin

            outcome = PreflightPlugin(
                Path(self.cfg.workspace_dir), self.cfg.exec.timeout
            ).check(code, node_id)
            static_report = outcome
            if not outcome["admitted"]:
                from interpreter.interpreter_parallel import ExecutionResult

                messages = [
                    f"Preflight rejected candidate; report: {outcome['report_path']}",
                    *[
                        str(item.get("message") or item.get("code"))
                        for item in outcome["diagnostics"]
                    ],
                ]
                return ExecutionResult(
                    term_out=messages,
                    exec_time=0.0,
                    exc_type="PreflightRejected",
                    exc_info={"report_path": outcome["report_path"]},
                    exc_stack=[],
                )
        with self._prepared_lock:
            prepared = self._prepared.pop(node_id, None)
        if prepared is not None:
            digest = hashlib.sha256(code.encode()).hexdigest()
            if prepared[0] != digest:
                raise ValueError("Prepared prediction does not match candidate source")
            handoff = dict(prepared[1])
        else:
            handoff = self._predict_candidate(code, node_id)
        handoff["static_report"] = static_report
        if "scheduler" in self.enabled:
            with self._scheduler_init_lock:
                if self._scheduler is None:
                    from .scheduler import SchedulerPlugin

                    self._scheduler = SchedulerPlugin(
                        self.cfg, hwkd_enabled=("hwkd" in self.enabled)
                    )
                scheduler = self._scheduler
            preflight_v3 = self._ensure_preflight_v3() if v3_enabled else None
            result = scheduler.execute(code, node_id, **handoff, preflight_v3=preflight_v3)
        elif v3_enabled:
            from interpreter.interpreter_parallel import ExecutionResult, Interpreter
            from .preflight import write_v3_decision
            from .scheduler import _link_candidate_input, _task_key_from_data_dir

            workspace = Path(self.cfg.workspace_dir).resolve()
            run_wd = workspace
            safe_id = re.sub(r"[^A-Za-z0-9_-]", "_", str(node_id))
            source_dir = workspace / "working" / "preflight_sources" / safe_id
            source_dir.mkdir(parents=True, exist_ok=True)
            if (workspace / "input").is_dir():
                _link_candidate_input(source_dir, workspace)
            source = source_dir / "runfile.py"
            submitted_source = Interpreter.replace_submission_name(code, node_id)
            source.write_text(submitted_source, encoding="utf-8")
            coord = self._ensure_preflight_v3()
            v3_handle = coord.submit_candidate(
                node_id=str(node_id),
                source_path=source,
                code=submitted_source,
                task_name=_task_key_from_data_dir(getattr(self.cfg, "data_dir", "")),
                data_dir=Path(str(getattr(self.cfg, "data_dir", "") or run_wd / "input")),
                run_wd=run_wd,
                target_gpu_name=os.environ.get("LIGHTNING_TARGET_GPU_NAME") or None,
            )
            try:
                v3_cur = v3_handle.poll()
                if not v3_cur.get("admission_allowed"):
                    v3_handle.cancel("initial_rejected")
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
                result = default_execute()
                final_decision = v3_handle.poll()
                write_v3_decision(
                    run_wd=run_wd,
                    node_id=node_id,
                    decision=final_decision,
                    execution_status="completed" if getattr(result, "exc_type", None) is None else "failed",
                )
            finally:
                v3_handle.cancel("execution_finished")
                coord.release_handle(str(node_id), v3_handle.source_sha256)
        else:
            result = default_execute()
        if static_report and static_report.get("warnings"):
            result.preflight_warnings = static_report["warnings"]
        return result

    def close(self) -> None:
        if self._scheduler is not None:
            self._scheduler.close()
        if self._preflight_v3 is not None:
            self._preflight_v3.close()
            self._preflight_v3 = None
