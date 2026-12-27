"""Unit tests verifying ML-Master plugin fixes for SwiftMLE v0.4.x + v5.1.1 + PerfSeer."""

from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MLMASTER_ROOT = PROJECT_ROOT / "Agent" / "ML-Master"
V3_SRC = PROJECT_ROOT / "nn-model-preflight-checker" / "src"

for _p in (str(MLMASTER_ROOT), str(PROJECT_ROOT), str(V3_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from localml_scheduler.scheduler.hardware_concurrency import LEGACY_CEILING  # noqa: E402
from plugins.manager import PluginManager  # noqa: E402
from plugins.preflight import load_preflight_v3_module, preflight_v3_guidance  # noqa: E402
from plugins.scheduler import SchedulerPlugin  # noqa: E402


def _make_cfg(workspace: Path, data_dir: Path, *, max_parallel_run: int = 5, timeout: int = 600) -> SimpleNamespace:
    return SimpleNamespace(
        workspace_dir=str(workspace),
        data_dir=str(data_dir),
        exp_name="test-mlmaster-v4",
        exec=SimpleNamespace(timeout=timeout, max_parallel_run=max_parallel_run),
    )


class _FakeJobState:
    def __init__(self, status_value: str, *, started_at: float | None = None, status_reason: str = "") -> None:
        self.status = SimpleNamespace(value=status_value)
        self.started_at = started_at
        self.finished_at = None
        self.status_reason = status_reason


class _FakeV3Handle:
    def __init__(
        self,
        *,
        polls: list[dict],
        requires_gpu: bool = True,
        source_sha256: str = "deadbeef",
    ) -> None:
        self._polls = list(polls)
        self._idx = 0
        self.requires_gpu = requires_gpu
        self.source_sha256 = source_sha256
        self.cancelled_reasons: list[str] = []

    def poll(self) -> dict:
        if self._idx < len(self._polls):
            val = self._polls[self._idx]
            self._idx += 1
            return val
        return self._polls[-1]

    def cancel(self, reason: str) -> None:
        self.cancelled_reasons.append(reason)


class _FakeV3Coordinator:
    def __init__(self, handle: _FakeV3Handle) -> None:
        self.handle = handle
        self.submitted: list[dict] = []
        self.released: list[tuple[str, str]] = []
        self.closed = False

    def submit_candidate(self, **kwargs) -> _FakeV3Handle:
        self.submitted.append(kwargs)
        return self.handle

    def release_handle(self, node_id: str, source_sha256: str) -> None:
        self.released.append((node_id, source_sha256))

    def close(self) -> None:
        self.closed = True


class TestMLMasterPluginFixes(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.workspace = self.root / "ws"
        (self.workspace / "input").mkdir(parents=True)
        (self.workspace / "working").mkdir(parents=True)
        self.data_dir = self.root / "detecting-insults-in-social-commentary" / "prepared" / "public"
        self.data_dir.mkdir(parents=True)
        (self.data_dir / "train.csv").write_text("Insult,Date,Comment\n0,,hi\n", encoding="utf-8")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_bug1_gid_check_and_isolated_subdirs(self) -> None:
        cfg = _make_cfg(self.workspace, self.data_dir)
        plugin = SchedulerPlugin(cfg)
        fake_handle = _FakeV3Handle(
            polls=[{
                "checker_status": "FAIL",
                "admission_allowed": False,
                "provisional": False,
                "validated": False,
                "terminal": True,
                "diagnostics": [{"message": "missing contract"}],
            }],
        )
        coord = _FakeV3Coordinator(fake_handle)
        env = {
            "LIGHTNING_CANDIDATE_RUNNER_SOCKET": str(self.root / "s.sock"),
            "LIGHTNING_CANDIDATE_RUN_ROOT": str(self.root),
            "LIGHTNING_DIRECT_FIRST_THREE": "0",
            "LIGHTNING_PREFLIGHT_STAGED_IMAGE": "",
        }
        with patch.dict(os.environ, env, clear=False):
            result = plugin.execute("print('hello')\n", "node1", preflight_v3=coord)
        self.assertEqual(result.exc_type, "PreflightRejected")
        source_dir = self.workspace / "working" / "scheduler_sources" / "node1"
        self.assertTrue((source_dir / "submission").is_dir())
        self.assertTrue((source_dir / "working").is_dir())
        self.assertEqual(stat.S_IMODE((source_dir / "submission").stat().st_mode) & 0o070, 0o070)
        self.assertEqual(stat.S_IMODE((source_dir / "working").stat().st_mode) & 0o070, 0o070)
        self.assertEqual(coord.released, [("node1", "deadbeef")])

        # Foreign gid must still be rejected.
        real_lstat = Path.lstat

        def _foreign_lstat(path_obj: Path, *args, **kwargs):
            st = real_lstat(path_obj, *args, **kwargs)
            if path_obj.name == "node2":
                return SimpleNamespace(
                    st_mode=st.st_mode,
                    st_uid=os.geteuid(),
                    st_gid=os.getegid() + 777 if (os.getegid() + 777) != 1000 else 1001,
                )
            return st

        with patch.dict(os.environ, env, clear=False), patch.object(Path, "lstat", _foreign_lstat):
            with self.assertRaisesRegex(RuntimeError, "unsafe owner or type"):
                plugin.execute("print('hello')\n", "node2", preflight_v3=coord)

    def test_bug2_preflight_v3_guidance_and_loader(self) -> None:
        v3_mod = load_preflight_v3_module()
        self.assertTrue(str(v3_mod.model_preflight.__version__).startswith("0.4."))
        # Confirm ML-Master's package root stays ahead of MLEvolve on sys.path.
        self.assertNotIn(str(PROJECT_ROOT / "Agent" / "MLEvolve"), sys.path[:1])

        cfg_insults = _make_cfg(self.workspace, self.data_dir)
        pm_off = PluginManager(cfg_insults, enabled={"preflight", "scheduler"})
        with patch.dict(os.environ, {"LIGHTNING_PREFLIGHT_V3": "0", "LIGHTNING_PREFLIGHT_STAGED_IMAGE": ""}, clear=False):
            self.assertIsNone(pm_off.preflight_guidance())

        with patch.dict(os.environ, {"LIGHTNING_PREFLIGHT_V3": "1"}, clear=False):
            lines = pm_off.preflight_guidance()
        self.assertIsNotNone(lines)
        joined = "\n".join(lines or [])
        self.assertIn("PREFLIGHT_SUBMISSION", joined)
        self.assertIn("sample_submission_null.csv", joined)
        self.assertIn("v0.4.x", joined)
        self.assertIn("never `'str'`", joined)

        # Verify 'str' dtype shorthand is normalized to schema-valid 'string'.
        inputs_cfg = {
            "features": {"text": {"shape": ["batch"], "dtype": "str"}},
            "target": {"shape": ["batch"], "dtype": "str", "convention": "binary"},
        }
        v3_mod._normalize_tensor_shapes(inputs_cfg)
        self.assertEqual(inputs_cfg["features"]["text"]["dtype"], "string")
        self.assertEqual(inputs_cfg["target"]["dtype"], "string")

        quest_lines = "\n".join(preflight_v3_guidance("google-quest-challenge"))
        self.assertIn("google-quest-challenge", quest_lines)
        self.assertIn("['batch', 30]", quest_lines)

    def test_bug2_real_v3_coordinator_rejects_missing_contract_and_bad_code(self) -> None:
        cfg = _make_cfg(self.workspace, self.data_dir)
        pm = PluginManager(cfg, enabled={"preflight"})
        try:
            with patch.dict(
                os.environ,
                {
                    "LIGHTNING_PREFLIGHT_V3": "1",
                    "LIGHTNING_TARGET_GPU_NAME": "NVIDIA A100-80GB",
                    "LIGHTNING_PREFLIGHT_MAX_WORKERS": "1",
                },
                clear=False,
            ):
                # Missing PREFLIGHT_SUBMISSION must fail closed before executing default_execute.
                called = False

                def _never_run():
                    nonlocal called
                    called = True
                    raise AssertionError("default_execute should not be called")

                res = pm.execute("import torch\nx = 1\n", "missing_contract", _never_run)
                self.assertFalse(called)
                self.assertEqual(res.exc_type, "PreflightRejected")
                decision_path = Path(res.exc_info["report_path"])
                self.assertTrue(decision_path.is_file())
                decision = json.loads(decision_path.read_text(encoding="utf-8"))
                self.assertEqual(decision["execution_status"], "not_started")
                self.assertFalse(decision["admission_allowed"])
        finally:
            pm.close()

    def test_bug2_cpu_only_job_metadata_and_late_rejection_cancels(self) -> None:
        cfg = _make_cfg(self.workspace, self.data_dir)
        plugin = SchedulerPlugin(cfg)
        fake_client = MagicMock()
        submitted_jobs: list = []

        def _submit(job):
            submitted_jobs.append(job)
            return SimpleNamespace(job_id="job-123")

        fake_client.submit.side_effect = _submit
        fake_client.inspect.side_effect = [
            _FakeJobState("PENDING", started_at=None),
            _FakeJobState("CANCELLED", started_at=None, status_reason="cancelled"),
        ]
        fake_client.scheduler_service_active.return_value = True
        plugin.client = fake_client

        handle = _FakeV3Handle(
            requires_gpu=False,
            source_sha256="abc123",
            polls=[
                {"checker_status": "PASS_INCONCLUSIVE", "admission_allowed": True, "provisional": True, "terminal": False},
                {"checker_status": "FAIL", "admission_allowed": False, "provisional": False, "terminal": True,
                 "diagnostics": [{"message": "late cpu check failed"}]},
            ],
        )
        coord = _FakeV3Coordinator(handle)
        with patch.dict(os.environ, {"LIGHTNING_PREFLIGHT_STAGED_IMAGE": ""}, clear=False):
            res = plugin.execute("print('cpu')\n", "node_cpu", preflight_v3=coord)

        self.assertEqual(len(submitted_jobs), 1)
        job = submitted_jobs[0]
        self.assertFalse(job.packing.eligible)
        self.assertFalse(job.resource_requirements.requires_gpu)
        self.assertIs(job.metadata.get("requires_gpu"), False)
        fake_client.cancel.assert_called_once_with("job-123")
        self.assertEqual(res.exc_type, "PreflightRejected")
        self.assertEqual(res.exc_info["execution_status"], "cancelled_before_start")
        self.assertEqual(res.exc_info["scheduler_started"], False)
        decision = json.loads(Path(res.exc_info["report_path"]).read_text(encoding="utf-8"))
        self.assertEqual(decision["execution_status"], "cancelled_before_start")
        self.assertTrue(decision["cancel_requested"])
        self.assertEqual(coord.released, [("node_cpu", "abc123")])

    def test_bug3_and_bug4_scheduler_cap_opaque_hwkd_and_perfseer_wiring(self) -> None:
        cfg = _make_cfg(self.workspace, self.data_dir, max_parallel_run=5)
        plugin = SchedulerPlugin(cfg, hwkd_enabled=True)
        captured_settings = {}

        class _FakeClient:
            def __init__(self, settings) -> None:
                captured_settings["settings"] = settings

            def scheduler_service_active(self) -> bool:
                return True

        env = {
            "LIGHTNING_SCHEDULER_DECISION_MODE": "adaptive_fifo_v511",
            "LIGHTNING_V511_CAMPAIGN_ID": "test-camp-1",
            "LIGHTNING_TARGET_GPU_NAME": "NVIDIA A100-80GB",
            "LIGHTNING_STUDENT_RELEASE_PATH": str(self.root / "release"),
            "LIGHTNING_STUDENT_MODEL_PATH": str(self.root / "release" / "S_A100"),
            "LIGHTNING_V511_PARALLEL_CAP": "",
            "LIGHTNING_V511_OPAQUE_GPU_MIB": "",
            "LIGHTNING_V511_OPAQUE_HOST_MIB": "",
            "LIGHTNING_SCHEDULER_PACKING_BACKEND": "",
            "LIGHTNING_V511_PAIRED_TRAINING_EVIDENCE": "",
        }
        with patch.dict(os.environ, env, clear=False), patch(
            "localml_scheduler.client.SchedulerClient", _FakeClient
        ):
            plugin._start_client()
            opaque_gpu = os.environ["LIGHTNING_V511_OPAQUE_GPU_MIB"]
            opaque_host = os.environ["LIGHTNING_V511_OPAQUE_HOST_MIB"]
            pp_parts = os.environ["PYTHONPATH"].split(os.pathsep)

        settings = captured_settings["settings"]
        self.assertTrue(settings.hardware_knowledge_graph.enabled)
        self.assertTrue(settings.hardware_feature_db.enabled)
        self.assertEqual(settings.gpu_scheduler.parallel_job_cap, min(5, LEGACY_CEILING))
        self.assertEqual(settings.gpu_scheduler.packing_backend, "cuda_process")
        self.assertEqual(opaque_gpu, "10000")
        self.assertEqual(opaque_host, "8192")
        self.assertEqual(settings.prediction.mode, "ml_predictor")
        self.assertEqual(settings.prediction.student_release_path, str(self.root / "release"))
        self.assertEqual(settings.prediction.student_model_path, str(self.root / "release" / "S_A100"))
        self.assertEqual(settings.prediction.cpu_threads, 1)
        # Ensure ML-Master root precedes MLEvolve root in PYTHONPATH.
        self.assertLess(pp_parts.index(str(MLMASTER_ROOT)), pp_parts.index(str(PROJECT_ROOT / "Agent" / "MLEvolve")))

        # Explicit LIGHTNING_V511_PARALLEL_CAP override must still be honored.
        env_override = {**env, "LIGHTNING_V511_PARALLEL_CAP": "4"}
        with patch.dict(os.environ, env_override, clear=False), patch(
            "localml_scheduler.client.SchedulerClient", _FakeClient
        ):
            plugin._start_client()
        self.assertEqual(captured_settings["settings"].gpu_scheduler.parallel_job_cap, 4)

    def test_real_code_quality_db_blocks_bad_candidate_in_mlmaster(self) -> None:
        cfg = _make_cfg(self.workspace, self.data_dir)
        pm = PluginManager(cfg, enabled={"preflight"})
        bad_code = """
import torch
import torch.nn as nn

PREFLIGHT_SUBMISSION = {
    'version': 1,
    'kind': 'pytorch',
    'entrypoint': 'candidate:train',
    'dependencies': [],
    'resources': [
        {'name': 'train', 'kind': 'dataset', 'path': './input/train.csv', 'required': True, 'startup_read': True},
    ],
    'inputs': {
        'source': 'files',
        'features': {'x': {'shape': ['batch', 8], 'dtype': 'float32'}},
        'target': {'shape': ['batch', 1], 'dtype': 'float32', 'convention': 'binary'},
    },
    'settings': {'seed': 42, 'train_batch_size': 16, 'cpu_batch_size': 2, 'precision': 'fp32', 'device': 'cuda', 'parameters': {}},
    'pipeline': {
        'dataset': 'candidate:dataset',
        'transform': 'candidate:transform',
        'collate': 'candidate:collate',
        'model': 'candidate:model',
        'optimizer': 'candidate:optimizer',
        'forward': 'candidate:forward',
        'loss': 'candidate:loss',
    },
}

def dataset(context): return []
def transform(sample, context): return sample
def collate(samples, context): return {'features': {'x': torch.zeros(len(samples), 8)}, 'target': torch.zeros(len(samples), 1)}
def model(context): return nn.Linear(8, 1)
def optimizer(model, context): return torch.optim.AdamW(model.parameters(), lr=1e-3)
def forward(model, batch, context): return model(batch['features']['x'])
def loss(outputs, batch, context):
    crit = nn.BCELoss()
    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
        return crit(outputs, batch['target'])
def train(state, context): pass
"""
        try:
            with patch.dict(
                os.environ,
                {
                    "LIGHTNING_PREFLIGHT_V3": "1",
                    "LIGHTNING_TARGET_GPU_NAME": "NVIDIA A100-80GB",
                    "LIGHTNING_PREFLIGHT_MAX_WORKERS": "1",
                },
                clear=False,
            ):
                res = pm.execute(bad_code, "bad_bce_node", lambda: (_ for _ in ()).throw(AssertionError("should not run")))
                self.assertEqual(res.exc_type, "PreflightRejected")
                decision_path = Path(res.exc_info["report_path"])
                self.assertEqual(decision_path, self.workspace / "preflight" / "bad_bce_node" / "decision_v3.json")
                self.assertTrue(decision_path.is_file())
                decision = json.loads(decision_path.read_text(encoding="utf-8"))
                self.assertFalse(decision["admission_allowed"])
                self.assertEqual(decision["execution_status"], "not_started")
                joined = "\n".join(res.term_out)
                self.assertTrue("BCE" in joined or "autocast" in joined or "SRC_" in joined, joined)
        finally:
            pm.close()

    def test_mcts_discard_candidate_unlocks_draft_ancestor_without_deadlock(self) -> None:
        from agent.mcts_agent import MCTSAgent
        from interpreter.interpreter_parallel import ExecutionResult
        from search.mcts_node import MCTSNode

        root = MCTSNode(stage="root", code="")
        draft = MCTSNode(parent=root, stage="draft", plan="d", code="c")
        draft.step = 1
        draft.is_buggy = False
        draft.lock = True
        draft.visits = 3
        draft.total_reward = 2.0
        root.children.add(draft)

        improve = MCTSNode(parent=draft, stage="improve", plan="i", code="ci")
        improve.step = 2
        improve.is_buggy = False
        improve.visits = 1
        improve.total_reward = 0.5
        draft.children.add(improve)

        grandchild = MCTSNode(parent=improve, stage="improve", plan="g", code="cg")
        improve.children.add(grandchild)
        improve.add_expected_child_count()

        agent = MCTSAgent.__new__(MCTSAgent)
        agent.scfg = SimpleNamespace(
            num_drafts=1,
            num_improves=3,
            num_bugs=1,
            max_debug_depth=20,
            max_improve_failure=3,
            exploration_constant=1.414,
        )
        agent.cfg = SimpleNamespace(
            agent=SimpleNamespace(
                decay=SimpleNamespace(decay_type="constant", exploration_constant=1.414)
            )
        )
        agent.current_step = 2
        agent.is_root = lambda n: n is root

        rejected = ExecutionResult(
            term_out=["rejected"], exec_time=0.0, exc_type="PreflightRejected",
            exc_info={"scheduler_started": False}, exc_stack=[],
        )
        agent.discard_candidate(grandchild, rejected)

        self.assertNotIn(grandchild, improve.children)
        self.assertFalse(draft.lock)
        self.assertFalse(grandchild.lock)
        self.assertEqual(draft.visits, 3)
        self.assertEqual(draft.total_reward, 2.0)
        self.assertEqual(improve.visits, 1)
        self.assertEqual(improve.total_reward, 0.5)
        selected = agent.select(root)
        self.assertIsNotNone(selected)

    def test_mcts_parse_exec_result_fast_path_skips_llm_without_csv(self) -> None:
        from agent.mcts_agent import MCTSAgent
        from interpreter.interpreter_parallel import ExecutionResult
        from search.mcts_node import MCTSNode

        agent = MCTSAgent.__new__(MCTSAgent)
        agent.cfg = SimpleNamespace(workspace_dir=self.workspace)
        node = MCTSNode(stage="draft", plan="p", code="raise RuntimeError('boom')")
        exec_res = ExecutionResult(
            term_out=["Traceback (most recent call last):\n", "RuntimeError: boom\n"],
            exec_time=1.2,
            exc_type="RuntimeError",
            exc_info={},
            exc_stack=[],
        )
        with patch("agent.mcts_agent.query", side_effect=AssertionError("LLM should not be called")):
            parsed = agent.parse_exec_result(node, exec_res)
        self.assertTrue(parsed.is_buggy)
        self.assertIsNone(parsed.metric.value)
        self.assertIn("RuntimeError", parsed.analysis)
        self.assertIn("boom", parsed.analysis)

    def test_real_e2e_cpu_preflight_v3_and_scheduler(self) -> None:
        # Prepare workspace/input with enough rows for CPU startup & submission.
        inp_dir = self.workspace / "input"
        (inp_dir / "train.csv").write_text(
            "Insult,Date,Comment\n0,,ok\n1,,bad\n0,,fine\n1,,rude\n0,,good\n1,,mean\n",
            encoding="utf-8",
        )
        (self.data_dir / "train.csv").write_text(
            (inp_dir / "train.csv").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        (self.workspace / "submission").mkdir(exist_ok=True)
        cpu_code = """
import csv
from pathlib import Path
import numpy as np

PREFLIGHT_SUBMISSION = {
    'version': 1,
    'kind': 'cpu',
    'entrypoint': 'candidate:train',
    'dependencies': [],
    'resources': [
        {'name': 'training_rows', 'kind': 'dataset', 'path': './input/train.csv', 'required': True, 'startup_read': True},
    ],
    'inputs': {
        'source': 'files',
        'features': {'x': {'shape': ['batch', 2], 'dtype': 'float32'}},
        'target': {'shape': ['batch'], 'dtype': 'float32', 'convention': 'binary'},
    },
    'settings': {
        'seed': 7,
        'train_batch_size': 4,
        'cpu_batch_size': 2,
        'precision': 'fp32',
        'device': 'cpu',
        'parameters': {},
    },
    'pipeline': {
        'dataset': 'candidate:dataset',
        'transform': 'candidate:transform',
        'collate': 'candidate:collate',
        'model': 'candidate:model',
        'fit': 'candidate:fit',
        'predict': 'candidate:predict',
    },
}

def dataset(context):
    with open('./input/train.csv', newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))

def transform(row, context):
    text = row.get('Comment', '')
    return [float(len(text)), float('bad' in text or 'rude' in text or 'mean' in text)], float(row.get('Insult', 0))

def collate(samples, context):
    xs = np.array([s[0] for s in samples], dtype=np.float32)
    ys = np.array([s[1] for s in samples], dtype=np.float32)
    return {'features': {'x': xs}, 'target': ys}

def model(context):
    return {'mean': 0.5}

def fit(m, batch, context):
    m['mean'] = float(np.mean(batch['target']))

def predict(m, batch, context):
    return np.full((batch['features']['x'].shape[0],), m['mean'], dtype=np.float32)

def train(state, context):
    rows = dataset(context)
    batch = collate([transform(r, context) for r in rows], context)
    m = model(context)
    fit(m, batch, context)
    preds = predict(m, batch, context)
    Path('./submission').mkdir(parents=True, exist_ok=True)
    with open('./submission/submission.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['Insult'])
        for p in preds:
            w.writerow([float(p)])
    print(f'Final Validation Score: 0.75')

if __name__ == '__main__':
    train(None, {})
"""
        cfg = _make_cfg(self.workspace, self.data_dir, max_parallel_run=2, timeout=120)
        pm = PluginManager(cfg, enabled={"preflight", "scheduler"})
        env = {
            "LIGHTNING_PREFLIGHT_V3": "1",
            "LIGHTNING_PREFLIGHT_MAX_WORKERS": "2",
            "LIGHTNING_PREFLIGHT_CPU_TIMEOUT_SECONDS": "60",
            "LIGHTNING_PREFLIGHT_REDUCED_WORKLOAD": "1",
            "LIGHTNING_TARGET_GPU_NAME": "NVIDIA A100-80GB",
            "LIGHTNING_SCHEDULER_DECISION_MODE": "baseline",
            "LIGHTNING_V511_CAMPAIGN_ID": "",
            "LIGHTNING_DIRECT_FIRST_THREE": "0",
            "LIGHTNING_PREFLIGHT_STAGED_IMAGE": "",
            "LIGHTNING_CANDIDATE_RUNNER_SOCKET": "",
            "LIGHTNING_CANDIDATE_RUN_ROOT": "",
            "LIGHTNING_STUDENT_RELEASE_PATH": "",
            "LIGHTNING_STUDENT_MODEL_PATH": "",
        }
        try:
            with patch.dict(os.environ, env, clear=False):
                res = pm.execute(cpu_code, "e2e_cpu_1", lambda: (_ for _ in ()).throw(AssertionError("default unused")))
            decision_path = self.workspace / "preflight" / "e2e_cpu_1" / "decision_v3.json"
            self.assertTrue(decision_path.is_file(), f"Missing {decision_path}; exc={res.exc_type} out={res.term_out}")
            decision = json.loads(decision_path.read_text(encoding="utf-8"))
            self.assertTrue(decision["admission_allowed"], f"Unexpected reject: {decision}")
            self.assertEqual(decision["execution_status"], "completed", f"res={res}")
            self.assertIsNone(res.exc_type, f"out={res.term_out}")
            self.assertTrue((self.workspace / "submission" / "submission_e2e_cpu_1.csv").is_file())
        finally:
            pm.close()

    def test_preflight_v3_guidance_covers_all_eight_tasks(self) -> None:
        from plugins.preflight import preflight_v3_guidance

        tasks = {
            "petfinder-pawpularity-score": "./input/train",
            "cassava-leaf-disease-classification": "num_classes: 5",
            "uw-madison-gi-tract-image-segmentation": "multilabel",
            "seti-breakthrough-listen": "./input/train_labels.csv",
            "freesound-audio-tagging-2019": "./input/FSDKaggle2019.audio_train_curated",
            "google-quest-challenge": "['batch', 30]",
            "chaii-hindi-and-tamil-question-answering": "num_classes: <max_seq_len>",
            "detecting-insults-in-social-commentary": "./input/sample_submission_null.csv",
        }
        for task_id, expected_marker in tasks.items():
            joined = "\n".join(preflight_v3_guidance(task_id))
            self.assertIn("num_classes", joined)
            self.assertIn("validation_metric(predictions, batch, context)", joined)
            self.assertIn("SUB004", joined)
            self.assertIn(f"For {task_id},", joined)
            self.assertIn(expected_marker, joined)

    def test_mcts_discard_candidate_records_preflight_rejection_feedback(self) -> None:
        from agent.mcts_agent import MCTSAgent
        from interpreter.interpreter_parallel import ExecutionResult
        from search.mcts_node import MCTSNode

        root = MCTSNode(stage="root", code="")
        draft = MCTSNode(parent=root, stage="draft", plan="d", code="c")
        draft.step = 1
        draft.is_buggy = False
        draft.lock = True
        root.children.add(draft)

        child = MCTSNode(parent=draft, stage="improve", plan="try squad2", code="cg")
        draft.children.add(child)
        draft.add_expected_child_count()

        agent = MCTSAgent.__new__(MCTSAgent)
        rejected = ExecutionResult(
            term_out=[
                "Preflight v3 rejected candidate (FAIL): /tmp/decision_v3.json",
                "availability checks alone do not establish a CPU startup defect; CUDA execution remains untested",
                "dataset raised ValueError: `tiktoken` is required to read a `tiktoken` file.",
            ],
            exec_time=0.0,
            exc_type="PreflightRejected",
            exc_info={"scheduler_started": False},
            exc_stack=[],
        )
        agent.discard_candidate(child, rejected)

        self.assertNotIn(child, draft.children)
        self.assertFalse(draft.lock)
        mem = draft.fetch_child_memory()
        self.assertIn("Preflight-Rejected Attempt #1:", mem)
        self.assertIn("tiktoken", mem)
        self.assertNotIn("availability checks alone do not establish", mem)
        self.assertNotIn("Preflight v3 rejected candidate", mem)
        self.assertNotIn("There is no previous memory", mem)


if __name__ == "__main__":
    unittest.main()
