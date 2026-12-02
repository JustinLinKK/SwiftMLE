from __future__ import annotations

import json
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from localml_scheduler.adapters.mlevolve_runner import (
    _parse_training_quality,
    _secretless_worker_process_options,
    _stream_script_process,
    probe_mlevolve_script_job,
    run_mlevolve_script_job,
)
from localml_scheduler.checkpointing.manager import CheckpointManager
from localml_scheduler.execution.control import ControlPlane, TrainingControlHook
from localml_scheduler.execution.candidate_container import CandidateResult
from localml_scheduler.execution.runner_protocol import RunnerContext
from localml_scheduler.observability.events import EventLogger
from localml_scheduler.domain import (
    BatchProbeSpec,
    BatchResolution,
    CheckpointPolicy,
    PackingSpec,
    RuntimeProbeSpec,
    SafePointType,
    TrainingJob,
)
from localml_scheduler.config import SchedulerSettings
from localml_scheduler.storage.sqlite_store import SQLiteStateStore


def _build_context(settings: SchedulerSettings, job: TrainingJob) -> RunnerContext:
    store = SQLiteStateStore(settings)
    store.save_job(job)
    event_logger = EventLogger(store, settings.events_jsonl_path)
    checkpoint_manager = CheckpointManager(settings, store, event_logger)
    control_plane = ControlPlane(settings)
    control_plane.initialize_job(job.job_id)
    control_hook = TrainingControlHook(
        job, control_plane, checkpoint_manager, store, event_logger
    )
    return RunnerContext(
        job=job,
        settings=settings,
        store=store,
        event_logger=event_logger,
        control_hook=control_hook,
        checkpoint_manager=checkpoint_manager,
        cache_client=None,
    )


class MLEvolveRunnerTest(unittest.TestCase):
    def test_final_score_preserves_rmse_direction_from_epoch_markers(self) -> None:
        quality = _parse_training_quality(
            '\n'.join([
                'MLEVOLVE_EPOCH_METRIC {"epoch": 1, "metric": 21.0, "metric_name": "val_rmse"}',
                'MLEVOLVE_EPOCH_METRIC {"epoch": 2, "metric": 20.0, "metric_name": "val_rmse"}',
                'Final Validation Score: 20.0',
            ]),
            planned_epochs=2,
        )
        self.assertIs(quality['metric_maximize'], False)
        self.assertEqual(quality['best_metric'], 20.0)

    @unittest.skipUnless(os.name == "posix", "requires POSIX process groups")
    def test_timeout_stops_script_descendant_holding_output_pipe(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            marker = Path(tmpdir) / "descendant-survived"
            child = (
                "import pathlib,time; time.sleep(1.0); "
                f"pathlib.Path({str(marker)!r}).write_text('survived')"
            )
            parent = (
                "import subprocess,sys,time; "
                f"subprocess.Popen([sys.executable, '-c', {child!r}]); "
                "time.sleep(10)"
            )
            proc = subprocess.Popen(
                [sys.executable, "-c", parent], stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, text=True, start_new_session=True,
            )
            try:
                _stdout, _stderr, timed_out = _stream_script_process(
                    proc, SimpleNamespace(), started_at=time.time(), timeout=0.2,
                )
                self.assertTrue(timed_out)
                time.sleep(1.1)
                self.assertFalse(marker.exists())
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid, 9)
                    proc.wait(timeout=2)

    def test_secretless_gpu_worker_requires_no_credentials_or_service_token(self) -> None:
        context = SimpleNamespace(settings=SimpleNamespace(gpu_scheduler=SimpleNamespace(
            scheduler_decision_mode="adaptive_fifo_v511"
        )))
        with tempfile.TemporaryDirectory() as tmpdir:
            token = Path(tmpdir) / "serviceaccount-token"
            with patch("localml_scheduler.adapters.mlevolve_runner._NAUTILUS_SERVICE_ACCOUNT_TOKEN", token):
                with patch("localml_scheduler.adapters.mlevolve_runner.os.geteuid", return_value=0):
                    with patch.dict("os.environ", {"LIGHTNING_V511_SECRETLESS_GPU_WORKER": "1"}, clear=True):
                        self.assertEqual(
                            _secretless_worker_process_options(context),
                            {"user": 1002, "group": 1002, "extra_groups": [], "start_new_session": True},
                        )
                        with patch.dict("os.environ", {"DEEPSEEK_API_KEY": "fixture-only"}):
                            with self.assertRaisesRegex(RuntimeError, "credential variable"):
                                _secretless_worker_process_options(context)
                        token.write_text("fixture-only", encoding="utf-8")
                        with self.assertRaisesRegex(RuntimeError, "service-account token"):
                            _secretless_worker_process_options(context)

    def test_agent_candidate_without_isolation_never_spawns(self) -> None:
        for kwargs, campaign in (({"candidate_runner_socket": "/private/runner.sock"}, ""),
                                 ({}, "petfinder-v511-test")):
            context = SimpleNamespace(job=SimpleNamespace(
                config=SimpleNamespace(runner_kwargs=kwargs)
            ))
            with self.subTest(kwargs=kwargs, campaign=campaign):
                with patch.dict("os.environ", {"LIGHTNING_V511_CAMPAIGN_ID": campaign}):
                    with patch("localml_scheduler.adapters.mlevolve_runner.subprocess.Popen") as spawn:
                        with self.assertRaisesRegex(RuntimeError, "isolated runner"):
                            run_mlevolve_script_job(context)
                        with self.assertRaisesRegex(RuntimeError, "isolated runner"):
                            probe_mlevolve_script_job(context, 1, 1, 1)
                        spawn.assert_not_called()

    def test_agent_candidate_uses_isolated_socket_and_requires_start_receipt(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            run_root = Path(tmpdir)
            workspace = run_root / "working" / ("a" * 32)
            workspace.mkdir(parents=True)
            source = workspace / "runfile.py"
            source.write_text("print('candidate output')\n", encoding="utf-8")
            result_path = workspace / "result.json"
            settings = SchedulerSettings(runtime_root=run_root / "runtime")
            job = TrainingJob.create(
                runner_target="localml_scheduler.adapters.mlevolve_runner:run_mlevolve_script_job",
                baseline_model_id="isolated-candidate",
                baseline_model_path=str(source),
                runner_kwargs={
                    "script_path": str(source), "working_dir": str(workspace),
                    "result_path": str(result_path), "timeout": 30,
                    "candidate_runner_socket": str(run_root / "runner.sock"),
                    "candidate_run_root": str(run_root),
                },
                max_epochs=1,
                metadata={"node_id": "a" * 32, "placement_backend": "exclusive"},
            )
            context = _build_context(settings, job)
            response = CandidateResult(
                exit_code=0, stdout="candidate output\n", stderr="",
                timed_out=False, elapsed_seconds=1.25,
            )

            def submit(_socket, _node, _script, **kwargs):
                self.assertEqual(_node, "a" * 32)
                self.assertEqual(_script, "working/" + "a" * 32 + "/runfile.py")
                kwargs["on_started"](321)
                return response

            with patch.dict("os.environ", {"LIGHTNING_V511_CAMPAIGN_ID": "petfinder-v511-test"}):
                with patch("localml_scheduler.execution.candidate_runner_service.submit_candidate", side_effect=submit):
                    with patch("localml_scheduler.adapters.mlevolve_runner.subprocess.Popen") as spawn:
                        result = run_mlevolve_script_job(context)
                        spawn.assert_not_called()
            payload = json.loads(result_path.read_text(encoding="utf-8"))
            self.assertEqual(result["candidate_returncode"], 0)
            self.assertEqual(payload["exc_info"]["candidate_pid"], 321)
            self.assertEqual(payload["term_out"][0], "candidate output\n")
            self.assertEqual(payload["v511_source_sha256"], sha256(source.read_bytes()).hexdigest())
            self.assertGreater(payload["v511_runner_started_monotonic_ns"], 0)
            self.assertGreaterEqual(payload["v511_terminal_monotonic_ns"],
                                    payload["v511_runner_started_monotonic_ns"])

            with patch("localml_scheduler.execution.candidate_runner_service.submit_candidate", return_value=response):
                with self.assertRaisesRegex(RuntimeError, "did not confirm"):
                    run_mlevolve_script_job(context)

    def test_runtime_profile_is_persisted_before_script_exits(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            runtime_root = Path(tmpdir) / "runtime"
            working_dir = Path(tmpdir) / "workspace"
            working_dir.mkdir(parents=True, exist_ok=True)
            script_path = working_dir / "candidate.py"
            script_path.write_text(
                "\n".join(
                    [
                        "import time",
                        "print('MLEVOLVE_EPOCH_METRIC {\"epoch\": 1, \"metric\": 0.7, \"metric_name\": \"validation_score\"}', flush=True)",
                        "time.sleep(1.0)",
                        "print('MLEVOLVE_EPOCH_METRIC {\"epoch\": 2, \"metric\": 0.8, \"metric_name\": \"validation_score\"}', flush=True)",
                    ]
                ),
                encoding="utf-8",
            )
            settings = SchedulerSettings(runtime_root=runtime_root)
            job = TrainingJob.create(
                runner_target="localml_scheduler.adapters.mlevolve_runner:run_mlevolve_script_job",
                baseline_model_id="streaming-script",
                baseline_model_path=str(script_path),
                runner_kwargs={
                    "script_path": str(script_path),
                    "working_dir": str(working_dir),
                    "result_path": str(working_dir / "result.json"),
                    "timeout": 30,
                },
                runtime_probe=RuntimeProbeSpec(enabled=True),
                max_epochs=2,
                packing=PackingSpec(signature="streaming-runtime-profile"),
                metadata={"placement_backend": "exclusive"},
            )
            context = _build_context(settings, job)
            result: dict[str, object] = {}
            worker = threading.Thread(
                target=lambda: result.update(run_mlevolve_script_job(context))
            )
            worker.start()
            deadline = time.monotonic() + 0.8
            profiles = []
            while time.monotonic() < deadline:
                profiles = context.store.list_runtime_profiles(
                    signature="streaming-runtime-profile"
                )
                if profiles:
                    break
                time.sleep(0.02)
            self.assertTrue(worker.is_alive())
            self.assertEqual(len(profiles), 1)
            self.assertIsNotNone(profiles[0].estimated_total_runtime_seconds)
            worker.join(timeout=5)
            self.assertFalse(worker.is_alive())
            self.assertEqual(result["candidate_returncode"], 0)
            calibrated = context.store.list_runtime_profiles(
                signature="streaming-runtime-profile"
            )
            self.assertGreaterEqual(
                float(calibrated[0].estimated_total_runtime_seconds or 0.0), 0.9
            )

    def test_run_script_resolves_coupled_training_parameters_and_quality(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            runtime_root = Path(tmpdir) / "runtime"
            working_dir = Path(tmpdir) / "workspace"
            working_dir.mkdir(parents=True, exist_ok=True)
            script_path = working_dir / "candidate.py"
            script_path.write_text(
                "\n".join(
                    [
                        "import json",
                        "from pathlib import Path",
                        "from torch.utils.data import DataLoader",
                        "batch_size = 4",
                        "gradient_accumulation_steps = 4",
                        "learning_rate = 0.01",
                        "warmup_steps = 10",
                        "total_training_steps = 100",
                        "train_loader = DataLoader(list(range(20)), batch_size=batch_size)",
                        "Path('resolved.json').write_text(json.dumps({",
                        "    'batch': train_loader.batch_size,",
                        "    'accumulation': gradient_accumulation_steps,",
                        "    'learning_rate': learning_rate,",
                        "    'warmup_steps': warmup_steps,",
                        "    'scheduler_total_steps': total_training_steps,",
                        "}), encoding='utf-8')",
                        "print('MLEVOLVE_EPOCH_METRIC {\"epoch\": 1, \"metric\": 0.7, \"metric_name\": \"validation_score\"}')",
                        "print('MLEVOLVE_EPOCH_METRIC {\"epoch\": 2, \"metric\": 0.8, \"metric_name\": \"validation_score\"}')",
                        "print('Best epoch: 2')",
                        "print('Final Validation Score: 0.8')",
                    ]
                ),
                encoding="utf-8",
            )
            settings = SchedulerSettings(runtime_root=runtime_root)
            job = TrainingJob.create(
                runner_target="localml_scheduler.adapters.mlevolve_runner:run_mlevolve_script_job",
                baseline_model_id="script",
                baseline_model_path=str(script_path),
                runner_kwargs={
                    "script_path": str(script_path),
                    "working_dir": str(working_dir),
                    "result_path": str(working_dir / "result.json"),
                    "timeout": 30,
                    "batch_size": 4,
                },
                batch_probe=BatchProbeSpec(model_key="quality-script"),
                max_epochs=3,
                metadata={
                    "placement_backend": "exclusive",
                    "training_quality_contract": {
                        "proposed_physical_batch_size": 4,
                        "allowed_physical_batch_sizes": [4, 8],
                        "base_gradient_accumulation_steps": 4,
                        "target_effective_batch_size": 16,
                        "base_learning_rate": 0.01,
                        "learning_rate_scaling_policy": "linear",
                        "base_warmup_steps": 10,
                        "base_scheduler_total_steps": 100,
                        "planned_epochs": 3,
                    },
                },
            )
            job = BatchResolution.apply(job, 8)
            context = _build_context(settings, job)

            result = run_mlevolve_script_job(context)

            self.assertEqual(result["candidate_returncode"], 0)
            resolved = json.loads(
                (working_dir / "resolved.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                resolved,
                {
                    "batch": 8,
                    "accumulation": 2,
                    "learning_rate": 0.01,
                    "warmup_steps": 10,
                    "scheduler_total_steps": 100,
                },
            )
            observations = context.store.list_batch_size_observations(
                model_key="quality-script"
            )
            self.assertEqual(len(observations), 1)
            observation = observations[0]
            self.assertEqual(observation.batch_size, 8)
            self.assertEqual(observation.effective_batch_size, 16)
            self.assertEqual(observation.planned_epochs, 3)
            self.assertEqual(observation.completed_epochs, 2)
            self.assertEqual(observation.best_epoch, 2)
            self.assertEqual(observation.best_metric, 0.8)
            self.assertEqual(len(observation.convergence_curve), 2)

    def test_run_script_job_honors_resolved_batch_size_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            runtime_root = Path(tmpdir) / "runtime"
            working_dir = Path(tmpdir) / "workspace"
            working_dir.mkdir(parents=True, exist_ok=True)
            script_path = working_dir / "candidate.py"
            script_path.write_text(
                "\n".join(
                    [
                        "from pathlib import Path",
                        "from torch.utils.data import DataLoader",
                        "batch_size = 4",
                        "train_loader = DataLoader(list(range(20)), batch_size=batch_size, shuffle=True)",
                        "Path('batch_size.txt').write_text(str(train_loader.batch_size), encoding='utf-8')",
                    ]
                ),
                encoding="utf-8",
            )
            result_path = working_dir / "result.json"
            marker = working_dir / "selected_python.txt"
            selected_python = working_dir / "selected_python"
            selected_python.write_text(
                "#!/bin/sh\n"
                f"printf selected > '{marker}'\n"
                f"exec '{sys.executable}' \"$@\"\n",
                encoding="utf-8",
            )
            selected_python.chmod(0o755)
            settings = SchedulerSettings(runtime_root=runtime_root)
            job = TrainingJob.create(
                runner_target="localml_scheduler.adapters.mlevolve_runner:run_mlevolve_script_job",
                baseline_model_id="script",
                baseline_model_path=str(script_path),
                runner_kwargs={
                    "script_path": str(script_path),
                    "working_dir": str(working_dir),
                    "result_path": str(result_path),
                    "timeout": 30,
                    "candidate_python_executable": str(selected_python),
                },
                batch_probe=BatchProbeSpec(
                    enabled=True,
                    probe_target="localml_scheduler.adapters.mlevolve_runner:probe_mlevolve_script_job",
                ),
                checkpoint_policy=CheckpointPolicy(
                    save_every_n_steps=1, pause_mode=SafePointType.STEP
                ),
                metadata={"resolved_batch_size": 9, "placement_backend": "exclusive"},
            )
            context = _build_context(settings, job)

            result = run_mlevolve_script_job(context)

            self.assertEqual(result["candidate_returncode"], 0)
            self.assertEqual(result["batch_size_override"], 9)
            self.assertEqual(marker.read_text(encoding="utf-8"), "selected")
            self.assertEqual(
                (working_dir / "batch_size.txt").read_text(encoding="utf-8"), "9"
            )

    def test_probe_script_job_runs_successfully_with_batch_rewrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            runtime_root = Path(tmpdir) / "runtime"
            working_dir = Path(tmpdir) / "workspace"
            working_dir.mkdir(parents=True, exist_ok=True)
            script_path = working_dir / "candidate.py"
            script_path.write_text(
                "\n".join(
                    [
                        "import time",
                        "batch_size = 2",
                        "time.sleep(1)",
                    ]
                ),
                encoding="utf-8",
            )
            settings = SchedulerSettings(runtime_root=runtime_root)
            job = TrainingJob.create(
                runner_target="localml_scheduler.adapters.mlevolve_runner:run_mlevolve_script_job",
                baseline_model_id="script",
                baseline_model_path=str(script_path),
                runner_kwargs={
                    "script_path": str(script_path),
                    "working_dir": str(working_dir),
                    "result_path": str(working_dir / "result.json"),
                    "timeout": 30,
                    "probe_timeout_seconds": 1,
                    "probe_poll_interval_seconds": 0.2,
                },
                batch_probe=BatchProbeSpec(
                    enabled=True,
                    probe_target="localml_scheduler.adapters.mlevolve_runner:probe_mlevolve_script_job",
                ),
                checkpoint_policy=CheckpointPolicy(
                    save_every_n_steps=1, pause_mode=SafePointType.STEP
                ),
                metadata={"placement_backend": "exclusive"},
            )
            context = _build_context(settings, job)

            result = probe_mlevolve_script_job(
                context, batch_size=5, warmup_steps=1, measure_steps=1
            )

            self.assertTrue(result.fits)
            self.assertIn("probe", result.message or "")

    def test_probe_script_job_limits_epochs_and_batches(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            runtime_root = Path(tmpdir) / "runtime"
            working_dir = Path(tmpdir) / "workspace"
            working_dir.mkdir(parents=True, exist_ok=True)
            script_path = working_dir / "candidate.py"
            script_path.write_text(
                "\n".join(
                    [
                        "import json",
                        "from pathlib import Path",
                        "from torch.utils.data import DataLoader",
                        "batch_size = 2",
                        "num_epochs = 5",
                        "trace = []",
                        "train_loader = DataLoader(list(range(20)), batch_size=batch_size)",
                        "for epoch in range(num_epochs):",
                        "    for step, batch in enumerate(train_loader):",
                        "        trace.append({'epoch': epoch, 'step': step, 'size': int(len(batch))})",
                        "Path('probe_trace.json').write_text(json.dumps(trace), encoding='utf-8')",
                    ]
                ),
                encoding="utf-8",
            )
            settings = SchedulerSettings(runtime_root=runtime_root)
            job = TrainingJob.create(
                runner_target="localml_scheduler.adapters.mlevolve_runner:run_mlevolve_script_job",
                baseline_model_id="script",
                baseline_model_path=str(script_path),
                runner_kwargs={
                    "script_path": str(script_path),
                    "working_dir": str(working_dir),
                    "result_path": str(working_dir / "result.json"),
                    "timeout": 30,
                    "probe_timeout_seconds": 5,
                    "probe_poll_interval_seconds": 0.2,
                    "probe_max_epochs": 1,
                    "probe_max_train_batches": 3,
                },
                batch_probe=BatchProbeSpec(
                    enabled=True,
                    probe_target="localml_scheduler.adapters.mlevolve_runner:probe_mlevolve_script_job",
                ),
                checkpoint_policy=CheckpointPolicy(
                    save_every_n_steps=1, pause_mode=SafePointType.STEP
                ),
                metadata={"placement_backend": "exclusive"},
            )
            context = _build_context(settings, job)

            result = probe_mlevolve_script_job(
                context, batch_size=7, warmup_steps=1, measure_steps=1
            )

            self.assertTrue(result.fits)
            trace = json.loads(
                (working_dir / "probe_trace.json").read_text(encoding="utf-8")
            )
            self.assertEqual(len(trace), 3)
            self.assertEqual({entry["epoch"] for entry in trace}, {0})
            self.assertEqual([entry["step"] for entry in trace], [0, 1, 2])
            self.assertEqual([entry["size"] for entry in trace], [7, 7, 6])


if __name__ == "__main__":
    unittest.main()
