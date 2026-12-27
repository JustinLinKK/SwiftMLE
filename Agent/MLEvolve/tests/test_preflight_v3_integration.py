"""Unit and integration tests for Model Preflight v0.4.x + MLEvolve integration."""

from __future__ import annotations

import json
import os
import sys
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

import pytest

_MLEVOLVE_ROOT = Path(__file__).resolve().parents[1]
_PROJECT_ROOT = _MLEVOLVE_ROOT.parents[1]
for _p in (str(_MLEVOLVE_ROOT), str(_PROJECT_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from engine.preflight_v3 import (  # noqa: E402
    PreflightV3Coordinator,
    build_v3_manifest,
    classify_v3_update,
    extract_preflight_submission,
)
from engine.executor import ExecutionResult, Interpreter  # noqa: E402
from engine.search_node import SearchNode  # noqa: E402
from agents.prompts.impl_guideline import get_impl_guideline_from_agent  # noqa: E402
from model_preflight import CheckUpdate, PreflightSubmission, check as mp_check  # noqa: E402
from model_preflight.core.enums import Classification, Severity, StageStatus  # noqa: E402
from model_preflight.core.results import PreflightReport, StageResult  # noqa: E402


def _quest_pytorch_code(*, extra_requirements: dict | None = None, precision: str = "fp32") -> str:
    extra = f", 'requirements': {extra_requirements!r}" if extra_requirements is not None else ""
    return f"""
import csv
import torch
import torch.nn as nn

PREFLIGHT_SUBMISSION = {{
    'version': 1,
    'kind': 'pytorch',
    'entrypoint': 'candidate:train',
    'dependencies': [],
    'resources': [
        {{'name': 'training_rows', 'kind': 'dataset', 'path': './input/train.csv', 'required': True, 'startup_read': True}},
        {{'name': 'test_rows', 'kind': 'dataset', 'path': './input/test.csv', 'required': True, 'startup_read': False}},
        {{'name': 'sample_sub', 'kind': 'dataset', 'path': './input/sample_submission.csv', 'required': True, 'startup_read': False}},
    ],
    'inputs': {{
        'source': 'files',
        'features': {{'x': {{'shape': ['batch', 8], 'dtype': 'float32'}}}},
        'target': {{'shape': ['batch', 30], 'dtype': 'float32', 'convention': 'regression'}},
    }},
    'settings': {{
        'seed': 42,
        'train_batch_size': 4,
        'cpu_batch_size': 2,
        'precision': {precision!r},
        'device': 'cuda',
        'parameters': {{'lr': 1e-3}},
    }},
    'pipeline': {{
        'dataset': 'candidate:dataset',
        'transform': 'candidate:transform',
        'collate': 'candidate:collate',
        'model': 'candidate:model',
        'optimizer': 'candidate:optimizer',
        'forward': 'candidate:forward',
        'loss': 'candidate:loss',
    }}{extra},
}}

def dataset(context):
    with open(context['resources']['training_rows'], newline='') as f:
        return list(csv.DictReader(f))

def transform(sample, context):
    return [0.1] * 8, [0.5] * 30

def collate(samples, context):
    xs = torch.tensor([s[0] for s in samples], dtype=torch.float32)
    ys = torch.tensor([s[1] for s in samples], dtype=torch.float32)
    return {{'features': {{'x': xs}}, 'target': ys}}

def model(context):
    return nn.Linear(8, 30)

def optimizer(mod, context):
    return torch.optim.AdamW(mod.parameters(), lr=1e-3)

def forward(mod, batch, context):
    return mod(batch['features']['x'])

def loss(preds, batch, context):
    return nn.functional.mse_loss(preds, batch['target'])

def train(state, context):
    return None

if __name__ == '__main__':
    print('Final Validation Score: 0.5000')
"""


def _cpu_code() -> str:
    return """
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
        'features': {'x': {'shape': ['batch', 4], 'dtype': 'float32'}},
        'target': {'shape': ['batch'], 'dtype': 'float32', 'convention': 'regression'},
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

def dataset(context): return []
def transform(s, context): return s
def collate(xs, context): return {'features': {'x': xs}, 'target': xs}
def model(context): return {}
def fit(m, b, context): pass
def predict(m, b, context): return []
def train(state, context): pass
"""


def test_ast_contract_parsing_no_exec_and_errors(tmp_path: Path):
    side_effect_marker = tmp_path / "should_not_exist.txt"
    evil_code = f"""
from pathlib import Path
Path({str(side_effect_marker)!r}).write_text("executed")
PREFLIGHT_SUBMISSION = {{
    'version': 1,
    'kind': 'cpu',
    'bad': Path('x').as_posix(),
}}
"""
    parsed, err = extract_preflight_submission(evil_code)
    assert parsed is None and err and "pure literal" in err
    assert not side_effect_marker.exists()

    missing, merr = extract_preflight_submission("x = 1\n")
    assert missing is None and merr and "missing top-level literal PREFLIGHT_SUBMISSION" in merr

    valid, verr = extract_preflight_submission(_quest_pytorch_code())
    assert verr is None and isinstance(valid, dict) and valid["kind"] == "pytorch"

    valid_cpu, cerr = extract_preflight_submission(_cpu_code())
    assert cerr is None and valid_cpu is not None and valid_cpu["kind"] == "cpu"


def test_build_v3_manifest_hashes_targets_and_cpu_routing(tmp_path: Path):
    work = tmp_path / "work"
    inp = work / "input"
    inp.mkdir(parents=True)
    for name in ("train.csv", "test.csv", "sample_submission.csv"):
        (inp / name).write_text("id,col\n1,0.5\n", encoding="utf-8")

    src_dir = work / "scheduler_sources" / "n1"
    src_dir.mkdir(parents=True)
    py_src = src_dir / "runfile.py"
    code = _quest_pytorch_code()
    py_src.write_text(code, encoding="utf-8")

    manifest_path, meta = build_v3_manifest(
        source_path=py_src,
        code=code,
        node_id="n1",
        task_name="google-quest-challenge",
        data_dir=inp,
        run_wd=work,
        target_gpu_name="NVIDIA A10",
    )
    assert manifest_path is not None and manifest_path.is_file()
    assert meta["requires_gpu"] is True
    assert meta["target_profile"] == "nvidia/a10_24gb"
    loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert loaded["submission"]["entrypoint"] == "runfile:train"
    assert loaded["submission"]["pipeline"]["dataset"] == "runfile:dataset"
    assert loaded["submission"]["dependencies"] == []
    assert loaded["submission"]["target_environment"]["gpu"]["name"] == "NVIDIA A10"
    assert loaded["execution"]["reduced_workload"] is True
    assert loaded["execution"]["cache"] is False

    # CPU contract routes to cpu profile and requires_gpu=False.
    cpu_src = src_dir / "cpu_runfile.py"
    cpu_code = _cpu_code()
    cpu_src.write_text(cpu_code, encoding="utf-8")
    cpu_manifest_path, cpu_meta = build_v3_manifest(
        source_path=cpu_src,
        code=cpu_code,
        node_id="n2",
        task_name="google-quest-challenge",
        data_dir=inp,
        run_wd=work,
        target_gpu_name="NVIDIA A10",
    )
    assert cpu_manifest_path is not None
    assert cpu_meta["requires_gpu"] is False
    assert cpu_meta["target_profile"] == "cpu"


def test_five_state_admission_taxonomy_and_fail_closed():
    cases = [
        ("PASS", True, True, True, False, "PASS"),
        ("PASS_WITH_RISK", True, True, True, False, "PASS_WITH_RISK"),
        ("PASS_INCONCLUSIVE", True, True, False, True, "PASS_INCONCLUSIVE"),
        ("BLOCK_INCONCLUSIVE", True, False, False, False, "BLOCK_INCONCLUSIVE"),
        ("FAIL", True, False, False, False, "FAIL"),
        ("MYSTERY_STATUS", True, False, False, False, "BLOCK_INCONCLUSIVE"),
    ]
    for status, allowed_arg, exp_allowed, exp_val, exp_prov, exp_status in cases:
        upd = CheckUpdate(
            request_id="req1",
            candidate_id="cand1",
            candidate_hash="sha256:" + "a" * 64,
            manifest_hash="sha256:" + "b" * 64,
            status=status,
            sequence=1,
            terminal=True,
            admission_allowed=allowed_arg if status in {"PASS", "PASS_WITH_RISK", "PASS_INCONCLUSIVE", "MYSTERY_STATUS"} else False,
        )
        res = classify_v3_update(upd)
        assert res["checker_status"] == exp_status
        assert res["admission_allowed"] is exp_allowed
        assert res["validated"] is exp_val
        assert res["provisional"] is exp_prov


def _bind_triton_contract(tmp_path: Path, *, kind="triton", dependencies=None, target=True):
    contract = {
        "version": 1, "kind": kind, "entrypoint": "candidate:train",
        "code_files": ["helpers.py"], "dependencies": dependencies or [], "resources": [],
        "inputs": {"source": "procedural", "features": {
            "x": {"shape": ["batch", 17], "dtype": "float32"}}, "target": None},
        "settings": {},
        "pipeline": {role: "candidate:" + role for role in (
            ("inputs",) if kind == "triton" else
            ("dataset", "transform", "collate", "model", "optimizer", "forward", "loss"))},
        "operators": {"scale": {
            "backend": "triton", "implementation": "candidate:wrapper",
            "cpu_reference": "candidate:reference", "inputs": [
                {"shape": [17], "dtype": "float32"}], "gradient_inputs": [],
            "triton": {"kernels": ["candidate:kernel", "helpers:helper"],
                       "configurations": {"candidate:kernel": {"BLOCK": 32, "num_warps": 4}}}}},
    }
    if target:
        contract["target_environment"] = {
            "device": "cuda", "gpu": {"name": "NVIDIA A10"}, "platform": {"os": "linux"},
            "software": {"triton": "3.6.0"}}
    code = "PREFLIGHT_SUBMISSION = " + repr(contract) + "\n"
    source = tmp_path / "staged_candidate.py"
    source.write_text(code, encoding="utf-8")
    (tmp_path / "helpers.py").write_text("def helper(x): return x\n", encoding="utf-8")
    path, meta = build_v3_manifest(
        source_path=source, code=code, node_id="triton", task_name="triton",
        data_dir=tmp_path, run_wd=tmp_path,
    )
    assert path is not None and meta["requires_gpu"] is True
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("kind", ["triton", "pytorch"])
def test_triton_manifest_binds_references_and_observed_required_pins(tmp_path, monkeypatch, kind):
    from engine import preflight_v3
    from model_preflight.manifest.submission import validate_submission

    versions = {"torch": "2.10.0+cu128", "triton": "3.6.0", "numpy": "2.3.0"}
    monkeypatch.setattr(preflight_v3.importlib.metadata, "version", versions.__getitem__)
    monkeypatch.setattr(preflight_v3, "_populate_default_software", lambda _: pytest.fail("guessed target"))
    manifest = _bind_triton_contract(tmp_path, kind=kind, dependencies=[
        {"name": "torch"}, {"name": "triton", "version": "auto"}])
    submission = manifest["submission"]
    assert manifest["candidate"]["kind"] == submission["kind"] == kind
    assert submission["settings"]["device"] == "cuda"
    assert submission["entrypoint"] == "staged_candidate:train"
    assert all(ref.startswith("staged_candidate:") for ref in submission["pipeline"].values())
    operator = submission["operators"]["scale"]
    assert operator["implementation"] == "staged_candidate:wrapper"
    assert operator["cpu_reference"] == "staged_candidate:reference"
    assert operator["triton"]["kernels"] == ["staged_candidate:kernel", "helpers:helper"]
    assert operator["triton"]["configurations"] == {
        "staged_candidate:kernel": {"BLOCK": 32, "num_warps": 4}}
    assert {dep["name"]: dep["version"] for dep in submission["dependencies"]} == versions
    assert submission["target_environment"]["software"] == {"triton": "3.6.0"}
    assert manifest["target"]["profile"] == "unknown"
    validation = validate_submission(manifest)
    assert validation.status == "PASS", validation.issues
    assert validation.contract_sha256


@pytest.mark.parametrize("dependency,expected_code", [
    ({"name": "triton", "version": "0.0.1"}, "SET001"),
    ({"name": "triton", "version": "3.6.0", "required": False}, "SUB001"),
    ({"name": "triton", "required": False}, "SUB001"),
])
def test_triton_explicit_or_optional_pins_are_not_repaired(tmp_path, dependency, expected_code):
    from model_preflight.manifest.submission import validate_submission

    other = {"name": "unrelated-package", "version": "1.2.3", "required": False}
    manifest = _bind_triton_contract(tmp_path, dependencies=[dependency, other])
    assert manifest["submission"]["dependencies"][:2] == [dependency, other]
    assert sum(dep["name"] == "triton" for dep in manifest["submission"]["dependencies"]) == 1
    validation = validate_submission(manifest)
    assert validation.status == "FAIL"
    assert any(issue.code == expected_code for issue in validation.issues)


def test_missing_triton_package_remains_a_setup_failure(tmp_path, monkeypatch):
    from engine import preflight_v3
    from model_preflight.manifest.submission import validate_submission

    original_version = preflight_v3.importlib.metadata.version

    def version(name):
        if name == "triton":
            raise preflight_v3.importlib.metadata.PackageNotFoundError(name)
        return original_version(name)

    monkeypatch.setattr(preflight_v3.importlib.metadata, "version", version)
    manifest = _bind_triton_contract(tmp_path)
    dependency = next(dep for dep in manifest["submission"]["dependencies"] if dep["name"] == "triton")
    assert dependency["version"] == "missing"
    validation = validate_submission(manifest)
    assert validation.status == "FAIL"
    assert any(issue.code == "SET001" for issue in validation.issues)


def test_triton_missing_target_is_not_replaced_with_local_or_default_metadata(tmp_path, monkeypatch):
    from engine import preflight_v3
    from model_preflight.manifest.submission import validate_submission

    monkeypatch.delenv("LIGHTNING_TARGET_GPU_NAME", raising=False)
    monkeypatch.delenv("MLEVOLVE_HWKG_HARDWARE_ID", raising=False)
    monkeypatch.setattr(preflight_v3, "_populate_default_software", lambda _: pytest.fail("guessed target"))
    manifest = _bind_triton_contract(tmp_path, target=False)
    target = manifest["submission"]["target_environment"]
    assert target == {"device": "cuda", "gpu": {}, "software": {}, "platform": {}}
    validation = validate_submission(manifest)
    assert validation.status == "FAIL"
    assert any("intended GPU" in issue.message for issue in validation.issues)


def test_v3_coordinator_replaces_same_version_checker_from_another_checkout():
    import subprocess

    script = """
import sys
from types import ModuleType
foreign = ModuleType('model_preflight')
foreign.__version__ = '0.4.0'
foreign.__file__ = '/another-checkout/model_preflight/__init__.py'
sys.modules['model_preflight'] = foreign
sys.modules['model_preflight.foreign'] = ModuleType('model_preflight.foreign')
from engine import preflight_v3
assert preflight_v3.model_preflight.__version__.startswith('0.4.')
assert preflight_v3.Path(preflight_v3.model_preflight.__file__).resolve() == (
    preflight_v3._V3_SRC / 'model_preflight' / '__init__.py').resolve()
assert 'model_preflight.foreign' not in sys.modules
"""
    result = subprocess.run([sys.executable, "-c", script], cwd=_PROJECT_ROOT,
                            capture_output=True, text=True, timeout=30, check=False)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("alias", ["__main__:kernel", "staged_candidate:kernel"])
def test_triton_configuration_alias_collision_cannot_replace_selected_values(tmp_path, alias):
    _bind_triton_contract(tmp_path)
    source = tmp_path / "staged_candidate.py"
    contract, error = extract_preflight_submission(source.read_text(encoding="utf-8"))
    assert error is None
    contract["operators"]["scale"]["triton"]["configurations"][alias] = {"BLOCK": 64}
    code = "PREFLIGHT_SUBMISSION = " + repr(contract) + "\n"
    source.write_text(code, encoding="utf-8")
    path, meta = build_v3_manifest(
        source_path=source, code=code, node_id="collision", task_name="triton",
        data_dir=tmp_path, run_wd=tmp_path,
    )
    assert path is None
    assert any("conflicting Triton configurations" in issue for issue in meta["contract_issues"])


def test_real_model_preflight_contract_hardware_and_bwrap_fail_closed(tmp_path: Path):
    work = tmp_path / "work"
    inp = work / "input"
    inp.mkdir(parents=True)
    for name in ("train.csv", "test.csv", "sample_submission.csv"):
        (inp / name).write_text("id,col\n1,0.5\n", encoding="utf-8")

    src_dir = work / "scheduler_sources" / "real1"
    src_dir.mkdir(parents=True)
    py_src = src_dir / "runfile.py"
    ok_code = _quest_pytorch_code()
    py_src.write_text(ok_code, encoding="utf-8")

    ok_manifest, _ = build_v3_manifest(
        source_path=py_src,
        code=ok_code,
        node_id="real1",
        task_name="google-quest-challenge",
        data_dir=inp,
        run_wd=work,
        target_gpu_name="NVIDIA A10",
    )
    assert ok_manifest is not None

    # Full check must run contract/static/hardware and never issue a fake startup certificate when bwrap fails.
    report = mp_check(ok_manifest)
    stage_map = {s.name: s for s in report.stages}
    assert stage_map["submission_contract"].status is StageStatus.PASS
    assert stage_map["static_source"].status is StageStatus.PASS
    assert stage_map["hardware"].status is StageStatus.PASS
    if stage_map["startup"].status is not StageStatus.PASS:
        assert stage_map["startup"].status is StageStatus.INTERNAL_ERROR
        assert report.coverage["startup"]["certificate"] is False
        assert report.overall_status.value == "PASS_INCONCLUSIVE"
        assert report.coverage["inconclusive_admission"]["provisional"] is True

    # Missing required dataset asset must fail closed -> BLOCK_INCONCLUSIVE (SET001 prerequisite failure).
    missing_inp = tmp_path / "missing_work" / "input"
    missing_inp.mkdir(parents=True)
    missing_src = src_dir / "missing_res_runfile.py"
    missing_src.write_text(ok_code, encoding="utf-8")
    missing_manifest, _ = build_v3_manifest(
        source_path=missing_src,
        code=ok_code,
        node_id="real_missing",
        task_name="google-quest-challenge",
        data_dir=missing_inp,
        run_wd=tmp_path / "missing_work",
        target_gpu_name="NVIDIA A10",
    )
    assert missing_manifest is not None
    missing_report = mp_check(missing_manifest)
    assert missing_report.overall_status.value == "BLOCK_INCONCLUSIVE"
    assert missing_report.gpu_submission_recommended is False

    # Deliberately incompatible GPU architecture (min_compute_capability 10.0 on A10 8.6) -> FAIL.
    bad_code = _quest_pytorch_code(
        extra_requirements={"gpu": {"min_compute_capability": "10.0"}},
    )
    bad_src = src_dir / "bad_runfile.py"
    bad_src.write_text(bad_code, encoding="utf-8")
    bad_manifest, _ = build_v3_manifest(
        source_path=bad_src,
        code=bad_code,
        node_id="real_bad",
        task_name="google-quest-challenge",
        data_dir=inp,
        run_wd=work,
        target_gpu_name="NVIDIA A10",
    )
    assert bad_manifest is not None
    bad_report = mp_check(bad_manifest)
    bad_stages = {s.name: s for s in bad_report.stages}
    assert bad_stages["hardware"].status is StageStatus.FAIL
    assert bad_report.overall_status.value == "FAIL"
    assert bad_report.gpu_submission_recommended is False


class _FakeSubprocessService:
    def __init__(self, *, polls_before_fail: int | None = None, final_status: str = "PASS"):
        self.submitted_manifests: list[Path] = []
        self.cancel_calls: list[tuple[int, str]] = []
        self.polls_before_fail = polls_before_fail
        self.final_status = final_status
        self.closed = False
        self._poll_counts: dict[int, int] = {}

    def submit(self, manifest_path: Path) -> PreflightSubmission:
        idx = len(self.submitted_manifests)
        self.submitted_manifests.append(manifest_path)
        self._poll_counts[idx] = 0
        initial = CheckUpdate(
            request_id=f"req-{idx}",
            candidate_id=f"cand-{idx}",
            candidate_hash="sha256:" + "a" * 64,
            manifest_hash="sha256:" + "b" * 64,
            status="PASS_INCONCLUSIVE",
            sequence=1,
            terminal=False,
            admission_allowed=True,
        )
        fut: Future[CheckUpdate] = Future()
        fake_svc = self

        class _Req:
            def cancel(self, reason: str) -> bool:
                fake_svc.cancel_calls.append((idx, reason))
                if not fut.done():
                    fut.set_result(initial)
                return True

        class _Sub(PreflightSubmission):
            def poll(self) -> CheckUpdate:
                fake_svc._poll_counts[idx] += 1
                if (
                    fake_svc.polls_before_fail is not None
                    and fake_svc._poll_counts[idx] >= fake_svc.polls_before_fail
                ):
                    return CheckUpdate(
                        request_id=f"req-{idx}",
                        candidate_id=f"cand-{idx}",
                        candidate_hash="sha256:" + "a" * 64,
                        manifest_hash="sha256:" + "b" * 64,
                        status=fake_svc.final_status,
                        sequence=2,
                        terminal=True,
                        admission_allowed=fake_svc.final_status in {"PASS", "PASS_WITH_RISK", "PASS_INCONCLUSIVE"},
                    )
                return initial

        return _Sub(initial=initial, completion=fut, _request=_Req())  # type: ignore[arg-type]

    def close(self) -> None:
        self.closed = True


class _FakeSchedulerClient:
    def __init__(self, *, start_on_poll: int | None = None, finish_on_poll: int = 3):
        self.submitted_jobs = []
        self.cancelled_jobs: list[str] = []
        self.inspect_calls = 0
        self.start_on_poll = start_on_poll
        self.finish_on_poll = finish_on_poll
        self.status_value = "READY"
        self.started_at = None

    def submit(self, job):
        self.submitted_jobs.append(job)
        return SimpleNamespace(job_id=job.job_id)

    def inspect(self, job_id: str):
        self.inspect_calls += 1
        if self.status_value == "CANCELLED":
            return SimpleNamespace(
                status=SimpleNamespace(value="CANCELLED"),
                started_at=self.started_at,
                status_reason="cancelled",
            )
        if self.start_on_poll is not None and self.inspect_calls >= self.start_on_poll and self.started_at is None:
            self.status_value = "RUNNING"
            self.started_at = "2026-12-13T00:00:01Z"
        if self.inspect_calls >= self.finish_on_poll:
            self.status_value = "COMPLETED"
            self.started_at = self.started_at or "2026-12-13T00:00:01Z"
        return SimpleNamespace(
            status=SimpleNamespace(value=self.status_value),
            started_at=self.started_at,
            status_reason=None,
        )

    def cancel(self, job_id: str):
        self.cancelled_jobs.append(job_id)
        self.status_value = "CANCELLED"

    def scheduler_service_active(self) -> bool:
        return True


def _make_executor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_svc, *, plugins: str = "preflight,scheduler"):
    work = tmp_path / "work"
    inp = work / "input"
    inp.mkdir(parents=True, exist_ok=True)
    for name in ("train.csv", "test.csv", "sample_submission.csv"):
        (inp / name).write_text("id,col\n1,0.5\n", encoding="utf-8")
    cfg = SimpleNamespace(
        start_cpu_id="0",
        cpu_number="1",
        data_dir=str(inp),
        exp_id="google-quest-challenge",
        exp_name="quest_v3_test",
    )
    monkeypatch.setenv("LIGHTNING_PLUGINS", plugins)
    monkeypatch.setenv("LIGHTNING_PREFLIGHT_V3", "1")
    monkeypatch.setenv("LIGHTNING_TARGET_GPU_NAME", "NVIDIA A10")
    exe = Interpreter(
        working_dir=work,
        timeout=60,
        max_parallel_run=1,
        cfg=cfg,
    )
    exe._preflight_v3 = PreflightV3Coordinator(max_workers=4, service=fake_svc)
    return exe, work


def test_speculative_lifecycle_late_cancel_race_and_search_node(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("engine.executor.time.sleep", lambda *_: None)

    # 1. Early rejection when PREFLIGHT_SUBMISSION missing -> blocks before scheduler.
    fake_svc1 = _FakeSubprocessService()
    exe1, work1 = _make_executor(tmp_path / "c1", monkeypatch, fake_svc1)
    assert exe1.begin_speculation("print('no contract')", "n_missing") is False
    res_missing = exe1.run("print('no contract')", "n_missing")
    assert res_missing.exc_type == "PreflightRejected"
    assert res_missing.exc_info["checker_status"] == "BLOCK_INCONCLUSIVE"
    assert res_missing.exc_info["admission_allowed"] is False
    assert res_missing.exc_info["execution_status"] == "not_started"

    node = SearchNode(plan="missing", code="print('no contract')", stage="draft")
    node.absorb_exec_result(res_missing)
    assert node.preflight_checker_status == "BLOCK_INCONCLUSIVE"
    assert node.preflight_admission_allowed is False
    assert node.preflight_execution_status == "not_started"

    # 2. Provisional PASS_INCONCLUSIVE queues job; late FAIL cancels undispatched PENDING/READY job.
    fake_svc2 = _FakeSubprocessService(polls_before_fail=2, final_status="FAIL")
    exe2, _ = _make_executor(tmp_path / "c2", monkeypatch, fake_svc2)
    fake_client2 = _FakeSchedulerClient(start_on_poll=None, finish_on_poll=99)
    exe2._scheduler_client = fake_client2
    attempt2 = exe2.begin_speculation(_quest_pytorch_code(), "n_cancel")
    assert attempt2 is not False
    res_cancel = exe2.run(_quest_pytorch_code(), "n_cancel", preflight_attempt=attempt2)
    assert len(fake_client2.cancelled_jobs) == 1
    assert res_cancel.exc_type == "PreflightRejected"
    assert res_cancel.exc_info["checker_status"] == "FAIL"
    assert res_cancel.exc_info["execution_status"] == "cancelled_before_start"
    assert fake_svc2.cancel_calls

    # 3. Late FAIL after GPU job already started preserves real GPU outcome & records race.
    fake_svc3 = _FakeSubprocessService(polls_before_fail=2, final_status="FAIL")
    exe3, work3 = _make_executor(tmp_path / "c3", monkeypatch, fake_svc3)
    fake_client3 = _FakeSchedulerClient(start_on_poll=1, finish_on_poll=3)
    exe3._scheduler_client = fake_client3
    # Write real scheduler result JSON for n_race when completed.
    rdir = work3 / "scheduler_results"
    rdir.mkdir(parents=True, exist_ok=True)
    (rdir / "result_n_race.json").write_text(
        json.dumps({"term_out": ["Final Validation Score: 0.42"], "exec_time": 1.2, "exc_type": None, "exc_info": {}, "exc_stack": []}),
        encoding="utf-8",
    )
    res_race = exe3.run(_quest_pytorch_code(), "n_race")
    assert not fake_client3.cancelled_jobs
    assert res_race.exc_type is None
    assert res_race.exc_info["late_rejection_raced_with_gpu"] is True
    assert res_race.exc_info["execution_status"] == "completed"
    assert res_race.exc_info["checker_status"] == "FAIL"
    assert res_race.exc_info["admission_allowed"] is False

    # 4. Code edit invalidates old handle and cancels it before checking new revision; cleanup closes coordinator.
    src_old = _cpu_code()
    attempt_edit = exe3.begin_speculation(src_old, "n_edit")
    assert attempt_edit is not False
    assert attempt_edit.requires_gpu is False
    fake_client_cpu = _FakeSchedulerClient(start_on_poll=1, finish_on_poll=2)
    exe3._scheduler_client = fake_client_cpu
    (rdir / "result_n_edit.json").write_text(
        json.dumps({"term_out": ["Final Validation Score: 0.35"], "exec_time": 0.4, "exc_type": None, "exc_info": {}, "exc_stack": []}),
        encoding="utf-8",
    )
    modified_cpu = src_old + "\n# edited revision\n"
    res_cpu = exe3.run(modified_cpu, "n_edit", preflight_attempt=attempt_edit)
    assert res_cpu.exc_type is None
    assert fake_client_cpu.submitted_jobs[0].resource_requirements.requires_gpu is False
    assert any(reason == "code_modified_or_discarded" for _, reason in fake_svc3.cancel_calls)

    exe3.cleanup_session(-1)
    assert fake_svc3.closed is True


def test_impl_guideline_v3_opt_in_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    agent = SimpleNamespace(
        start_time=1000.0,
        current_step=0,
        acfg=SimpleNamespace(time_limit=10000.0, steps=50, expose_prediction=False, k_fold_validation=0),
        cfg=SimpleNamespace(
            exec=SimpleNamespace(timeout=600),
            data_dir=str(tmp_path / "google-quest-challenge" / "prepared" / "public"),
            pretrain_model_dir="",
        ),
        journal=None,
    )
    monkeypatch.setattr("agents.prompts.impl_guideline.time.time", lambda: 1000.0)
    monkeypatch.delenv("LIGHTNING_PREFLIGHT_V3", raising=False)
    monkeypatch.delenv("LIGHTNING_PREFLIGHT_ADAPTER_GUIDANCE", raising=False)
    monkeypatch.delenv("LIGHTNING_PREFLIGHT_STAGED_IMAGE", raising=False)
    monkeypatch.delenv("LIGHTNING_V511_PAIRED_TRAINING_EVIDENCE", raising=False)
    monkeypatch.delenv("LIGHTNING_PLUGINS", raising=False)

    base_lines = get_impl_guideline_from_agent(agent)["Implementation guideline"]
    assert not any("PREFLIGHT_SUBMISSION" in line for line in base_lines)

    monkeypatch.setenv("LIGHTNING_PREFLIGHT_V3", "1")
    v3_lines = get_impl_guideline_from_agent(agent)["Implementation guideline"]
    assert len(v3_lines) > len(base_lines)
    assert any("PREFLIGHT_SUBMISSION" in line for line in v3_lines)
    assert any("google-quest-challenge" in line for line in v3_lines)
    assert any("one selected real configuration" in line for line in v3_lines)
    assert any("complete executable fixture" in line for line in v3_lines)

    # Baseline Interpreter initialization with v3 unset stays completely disabled.
    monkeypatch.delenv("LIGHTNING_PREFLIGHT_V3", raising=False)
    monkeypatch.setenv("LIGHTNING_PLUGINS", "")
    base_work = tmp_path / "baseline_work"
    base_work.mkdir(parents=True, exist_ok=True)
    base_exe = Interpreter(
        working_dir=base_work,
        timeout=60,
        max_parallel_run=1,
        cfg=SimpleNamespace(start_cpu_id="0", cpu_number="1", data_dir=str(tmp_path), exp_id="t", exp_name="t"),
    )
    assert base_exe.preflight_v3_enabled is False
    assert base_exe.preflight_check is None


def test_extract_code_preserves_inline_triple_backticks():
    from utils.response import extract_code, extract_text_up_to_code

    raw_response = (
        "Here is a brief 2-sentence plan for text preprocessing.\n"
        "It strips markdown fences cleanly.\n"
        "```python\n"
        "import re\n\n"
        "_CODE_RE = re.compile(r\"```[\\s\\S]*?```|`[^`]+`\")\n\n"
        "def clean(text: str) -> str:\n"
        "    return _CODE_RE.sub(\" \", text)\n"
        "```\n"
    )
    extracted = extract_code(raw_response)
    nl_text = extract_text_up_to_code(raw_response)
    assert "def clean(" in extracted
    assert '_CODE_RE = re.compile' in extracted
    assert "brief 2-sentence plan" in nl_text
    compile(extracted, "<test>", "exec")


def test_stepwise_coder_v3_opt_in_only(monkeypatch: pytest.MonkeyPatch):
    from agents.coder.stepwise_coder import MetaAgent, StepwiseContext, create_default_step_agents

    prompt_base = {"Instructions": {"Implementation guideline": ["base"]}}
    ctx = StepwiseContext(stage="draft")
    step_results = [{"name": "step1", "plan": "p", "code": "x = 1"}]

    monkeypatch.delenv("LIGHTNING_PREFLIGHT_V3", raising=False)
    base_agents = create_default_step_agents()
    assert not any("PREFLIGHT v0.4.x" in g for ag in base_agents for g in ag.guidelines)
    meta = MetaAgent()
    base_merge_prompt = meta._build_merge_prompt("task", "preview", step_results, prompt_base, None, ctx)
    assert "PREFLIGHT_SUBMISSION" not in base_merge_prompt

    monkeypatch.setenv("LIGHTNING_PREFLIGHT_V3", "1")
    v3_agents = create_default_step_agents()
    assert all(any("PREFLIGHT v0.4.x" in g for g in ag.guidelines) for ag in v3_agents)
    v3_merge_prompt = meta._build_merge_prompt("task", "preview", step_results, prompt_base, None, ctx)
    assert "PREFLIGHT_SUBMISSION" in v3_merge_prompt
    assert "def train(state, context):" in v3_merge_prompt
    assert "one selected real autotune configuration" in v3_merge_prompt
    assert "all required forward/backward kernels" in v3_merge_prompt


def test_build_v3_manifest_auto_hashes_local_assets_and_aliases(tmp_path: Path):
    from model_preflight.manifest.submission import validate_submission

    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "train.csv").write_text("id,text\n1,hello\n", encoding="utf-8")

    tok_dir = tmp_path / "local_tok"
    tok_dir.mkdir(parents=True, exist_ok=True)
    (tok_dir / "vocab.txt").write_text("hello\nworld\n", encoding="utf-8")

    work_root = tmp_path / "work"
    (work_root / "submission").mkdir(parents=True, exist_ok=True)
    src_dir = tmp_path / "src"
    src_dir.mkdir(parents=True, exist_ok=True)
    cand = src_dir / "runfile.py"
    code = f"""
PREFLIGHT_SUBMISSION = {{
    'version': 1,
    'kind': 'cpu',
    'entrypoint': 'candidate:train',
    'dependencies': ['sklearn'],
    'resources': [
        {{'name': 'train', 'kind': 'dataset', 'path': './input/train.csv', 'required': True, 'startup_read': True}},
        {{'name': 'tok', 'kind': 'tokenizer', 'path': {str(tok_dir)!r}, 'required': True}},
    ],
    'inputs': {{
        'features': {{'x': {{'shape': ['batch', 4], 'dtype': 'float32'}}}},
        'target': {{'shape': ['batch'], 'dtype': 'float32', 'convention': 'regression'}},
    }},
    'settings': {{
        'seed': 1, 'train_batch_size': 4, 'cpu_batch_size': 2,
        'precision': 'fp32', 'device': 'cpu', 'parameters': {{}},
    }},
    'pipeline': {{
        'dataset': 'candidate:dataset', 'transform': 'candidate:transform',
        'collate': 'candidate:collate', 'model': 'candidate:model',
        'fit': 'candidate:fit', 'predict': 'candidate:predict',
    }},
}}
def dataset(c): return []
def transform(s, c): return s
def collate(s, c): return s
def model(c): return None
def fit(m, b, c): return None
def predict(m, b, c): return []
def train(st, c): return None
"""
    cand.write_text(code, encoding="utf-8")
    mpath, meta = build_v3_manifest(
        source_path=cand,
        code=code,
        node_id="alias_hash_test",
        task_name="google-quest-challenge",
        data_dir=data_dir,
        run_wd=work_root,
    )
    assert mpath is not None
    assert meta["contract_issues"] == []
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    sub = manifest["submission"]
    assert sub["inputs"]["source"] == "files"
    assert sub["dependencies"][0]["name"] == "scikit-learn"
    assert sub["dependencies"][0]["import_name"] == "sklearn"
    assert sub["dependencies"][0]["version"] != "missing"
    tok_res = [r for r in sub["resources"] if r["name"] == "tok"][0]
    assert len(tok_res.get("sha256", "")) == 64
    validation = validate_submission(manifest)
    assert validation.status == "PASS", validation.issues


def test_extract_preflight_submission_resolves_static_constants():
    code = """
MAX_Q_LEN = 128
TARGET_COLS = ['t1', 't2', 't3']
NUM_TARGETS = len(TARGET_COLS)
MODEL_NAME = 'deberta'
PREFLIGHT_SUBMISSION = {
    'version': 1,
    'kind': 'pytorch',
    'inputs': {
        'source': 'files',
        'features': {'q_ids': {'shape': ['batch', MAX_Q_LEN], 'dtype': 'int64'}},
        'target': {'shape': ['batch', NUM_TARGETS], 'dtype': 'float32', 'convention': 'regression'},
    },
    'settings': {
        'seed': 42, 'train_batch_size': 16, 'cpu_batch_size': 2,
        'precision': 'fp32', 'device': 'cuda',
        'parameters': {'model_name': MODEL_NAME, 'max_q_len': MAX_Q_LEN},
    },
}
"""
    val, err = extract_preflight_submission(code)
    assert err is None
    assert val is not None
    assert val["inputs"]["features"]["q_ids"]["shape"] == ["batch", 128]
    assert val["inputs"]["target"]["shape"] == ["batch", 3]
    assert val["settings"]["parameters"]["model_name"] == "deberta"

    bad_unknown = """
PREFLIGHT_SUBMISSION = {'x': UNKNOWN_VAR}
"""
    val2, err2 = extract_preflight_submission(bad_unknown)
    assert val2 is None
    assert err2 is not None and "SUB001" in err2

    bad_call = """
import os
PREFLIGHT_SUBMISSION = {'x': os.system('echo hi')}
"""
    val3, err3 = extract_preflight_submission(bad_call)
    assert val3 is None
    assert err3 is not None and "SUB001" in err3


def test_executor_v3_publishes_isolated_submission(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LIGHTNING_PLUGINS", "preflight,scheduler")
    monkeypatch.setenv("LIGHTNING_PREFLIGHT_V3", "1")
    monkeypatch.setenv("LIGHTNING_CANDIDATE_RUNNER_SOCKET", "/tmp/dummy.sock")
    monkeypatch.setenv("LIGHTNING_CANDIDATE_RUN_ROOT", str(tmp_path / "work"))
    monkeypatch.setenv("LIGHTNING_DIRECT_FIRST_THREE", "0")

    work = tmp_path / "work"
    (work / "input").mkdir(parents=True)
    (work / "input" / "train.csv").write_text("qa_id\n1\n", encoding="utf-8")
    node_id = "0" * 32
    sub_csv_src = work / "scheduler_sources" / node_id / "pre_review" / "submission" / f"submission_{node_id}.csv"
    sub_csv_src.parent.mkdir(parents=True)
    sub_csv_src.write_text("qa_id,x\n1,0.5\n", encoding="utf-8")

    fake_client = _FakeSchedulerClient(start_on_poll=1, finish_on_poll=1)
    orig_submit = fake_client.submit

    def submit_and_write(job):
        rpath = Path(job.config.runner_kwargs["result_path"])
        rpath.parent.mkdir(parents=True, exist_ok=True)
        rpath.write_text(
            json.dumps({"term_out": ["Final Validation Score: 0.42"], "exec_time": 1.0, "exc_type": None, "exc_info": {}, "exc_stack": []}),
            encoding="utf-8",
        )
        return orig_submit(job)

    fake_client.submit = submit_and_write  # type: ignore[method-assign]
    fake_svc = _FakeSubprocessService(polls_before_fail=1, final_status="PASS_INCONCLUSIVE")

    exe = Interpreter(
        working_dir=work,
        timeout=60,
        max_parallel_run=1,
        cfg=SimpleNamespace(start_cpu_id="0", cpu_number="1", data_dir=str(work / "input"), exp_id="google-quest-challenge", exp_name="t"),
    )
    exe._scheduler_client = fake_client
    exe._preflight_v3 = PreflightV3Coordinator(max_workers=4, service=fake_svc)

    code = _quest_pytorch_code()
    attempt = exe.begin_speculation(code, node_id)
    assert attempt is not False
    res = exe.run(code, node_id, preflight_attempt=attempt)
    assert res.exc_type is None
    published = work / "submission" / f"submission_{node_id}.csv"
    assert published.is_file()
    assert published.read_text(encoding="utf-8") == "qa_id,x\n1,0.5\n"
    exe.cleanup_session(-1)


def test_v511_a100_concurrent_packing_and_oom_hold(tmp_path: Path):
    import time as _time
    from localml_scheduler.domain import PackingSpec, TrainingJob
    from localml_scheduler.scheduler.hardware_concurrency import hardware_prior
    from localml_scheduler.scheduler.v511_production_admission import (
        ResourceSnapshot,
        decide_admission,
    )

    prior = hardware_prior(gpu_name="NVIDIA A100 80GB PCIe")
    alpha = prior["alpha"]
    assert alpha == 5

    src = tmp_path / "cand.py"
    src.write_text("print('ok')\n", encoding="utf-8")

    jobs = []
    for seq in range(1, 6):
        job = TrainingJob.create(
            runner_target="builtins.print",
            baseline_model_id=f"cand_{seq}",
            baseline_model_path=str(src),
            packing=PackingSpec(eligible=True),
        )
        job.queue_sequence = seq
        job.metadata["placement_backend"] = "cuda_process"
        jobs.append(job)

    backends = {"exclusive": True, "cuda_process": True}
    envelope = (10000, 8192)

    # 1st job admits as stack_anchor on cuda_process.
    snap0 = ResourceSnapshot(1000, 81920, 10000, 257573, _time.monotonic())
    d1 = decide_admission(
        queued=[jobs[0]],
        active=[],
        snapshot=snap0,
        controller_alpha=alpha,
        max_parallel=5,
        hardware_key="a100-pcie-80gb",
        packing_backend="cuda_process",
        backend_available=backends,
        trusted_reservations={},
        opaque_envelope_mib=envelope,
    )
    assert d1.allowed is True
    assert (d1.plan_mode, d1.backend_name) == ("stack_anchor", "cuda_process")

    # Jobs 2..5 admit as concurrent_group on cuda_process under realistic live usage.
    for count_active in range(1, 5):
        snap_k = ResourceSnapshot(
            1000 + 3000 * count_active,
            81920,
            10000 + 2000 * count_active,
            257573,
            _time.monotonic(),
        )
        dk = decide_admission(
            queued=[jobs[count_active]],
            active=jobs[:count_active],
            snapshot=snap_k,
            controller_alpha=alpha,
            max_parallel=5,
            hardware_key="a100-pcie-80gb",
            packing_backend="cuda_process",
            backend_available=backends,
            trusted_reservations={},
            opaque_envelope_mib=envelope,
        )
        assert dk.allowed is True, f"held unexpectedly at active={count_active}: {dk}"
        assert (dk.plan_mode, dk.backend_name) == ("concurrent_group", "cuda_process")

    # 4th job is held when live GPU usage spikes to 45000 MiB (budget=73728, occ=30000, res=10000 -> 85000 > 73728).
    snap_spike = ResourceSnapshot(45000, 81920, 16000, 257573, _time.monotonic())
    d_hold = decide_admission(
        queued=[jobs[3]],
        active=jobs[:3],
        snapshot=snap_spike,
        controller_alpha=alpha,
        max_parallel=5,
        hardware_key="a100-pcie-80gb",
        packing_backend="cuda_process",
        backend_available=backends,
        trusted_reservations={},
        opaque_envelope_mib=envelope,
    )
    assert d_hold.allowed is False
    assert d_hold.reason == "operator_envelope_exceeds_budget"


def test_scheduler_client_heartbeat_staleness_window(tmp_path: Path):
    from datetime import datetime, timedelta, timezone
    from localml_scheduler.client import SchedulerClient
    from localml_scheduler.config import SchedulerConfig

    settings = SchedulerConfig(runtime_root=tmp_path / "scheduler_runtime")
    settings.ensure_runtime_layout()
    client = SchedulerClient(settings)
    hb_path = settings.service_heartbeat_path

    def _write_hb(status: str, age_seconds: float) -> None:
        ts = (datetime.now(timezone.utc) - timedelta(seconds=age_seconds)).isoformat()
        hb_path.write_text(
            json.dumps({"pid": 1, "status": status, "updated_at": ts}),
            encoding="utf-8",
        )

    _write_hb("running", 12.0)
    assert client.scheduler_service_active() is True
    assert client.scheduler_service_active(max_staleness_seconds=2.0) is False

    _write_hb("running", 35.0)
    assert client.scheduler_service_active() is False

    _write_hb("stopped", 1.0)
    assert client.scheduler_service_active() is False


def test_interpreter_scheduler_service_is_alive_falls_back_to_live_thread(tmp_path: Path):
    import threading

    work = tmp_path / "work"
    (work / "input").mkdir(parents=True)
    exe = Interpreter(
        working_dir=work,
        timeout=60,
        max_parallel_run=2,
        cfg=SimpleNamespace(start_cpu_id="0", cpu_number="1", data_dir=str(work / "input"), exp_id="t", exp_name="t"),
    )
    stale_client = SimpleNamespace(scheduler_service_active=lambda: False)
    assert exe._scheduler_service_is_alive(stale_client) is False

    stop_event = threading.Event()
    gate = threading.Event()
    t = threading.Thread(target=gate.wait, kwargs={"timeout": 5.0}, daemon=True)
    t.start()
    try:
        exe._scheduler_service = SimpleNamespace(_thread=t, _stop_event=stop_event, stop=lambda: None)
        assert exe._scheduler_service_is_alive(stale_client) is True
        stop_event.set()
        assert exe._scheduler_service_is_alive(stale_client) is False
    finally:
        gate.set()
        t.join(timeout=2.0)
        exe.cleanup_session(-1)


def test_build_v3_manifest_normalizes_extra_settings_and_symbolic_shapes(tmp_path: Path):
    import jsonschema

    work = tmp_path / "work"
    data_dir = work / "input"
    data_dir.mkdir(parents=True)
    src = work / "cand.py"
    code = """
PREFLIGHT_SUBMISSION = {
    'version': 1,
    'kind': 'pytorch',
    'entrypoint': 'cand:train',
    'dependencies': [],
    'resources': [],
    'settings': {'train_batch_size': 16, 'eval_batch_size': 32, 'precision': 'fp32'},
    'inputs': {
        'features': {
            'input_ids': {'shape': ['B', 'seq_len'], 'dtype': 'int64'},
            'attention_mask': {'shape': ['batch', 'q_len'], 'dtype': 'int64'},
        },
        'target': {'shape': ['batch_size', 30], 'dtype': 'float32'},
    },
}

def train(state, context):
    return {}
"""
    src.write_text(code, encoding="utf-8")
    manifest_path, meta = build_v3_manifest(
        source_path=src,
        code=code,
        node_id="a" * 32,
        task_name="google-quest-challenge",
        data_dir=data_dir,
        run_wd=work,
        target_gpu_name="NVIDIA A100 80GB PCIe",
    )
    assert manifest_path is not None, meta
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sub = manifest["submission"]
    assert "eval_batch_size" not in sub["settings"]
    assert sub["settings"]["parameters"]["eval_batch_size"] == 32
    assert sub["inputs"]["features"]["input_ids"]["shape"] == ["batch", None]
    assert sub["inputs"]["features"]["attention_mask"]["shape"] == ["batch", None]
    assert sub["inputs"]["target"]["shape"] == ["batch", 30]
    schema = json.loads(
        (_PROJECT_ROOT / "nn-model-preflight-checker/src/model_preflight/manifest/schema_v1.json").read_text(
            encoding="utf-8"
        )
    )
    jsonschema.validate(instance=manifest, schema=schema)


def test_run_decoupled_supply_keeps_branch_locked_until_finalize(tmp_path: Path):
    import threading
    from engine.search_node import Journal
    from localml_scheduler.adapters.mlevolve_supply import run_decoupled_supply
    from utils.metric import MetricValue

    journal = Journal()
    root = SearchNode(parent=None, plan="(root)", code="", stage="root")
    root.visits = 2
    journal.append(root)
    drafts = []
    for idx in range(2):
        d = SearchNode(parent=root, plan=f"d{idx}", code="x=1", stage="draft", metric=MetricValue(0.4, maximize=True))
        d.is_buggy = False
        d.visits = 1
        d.total_reward = 0.0
        d.branch_id = idx + 1
        journal.append(d)
        drafts.append(d)

    first_started = threading.Event()
    release_first = threading.Event()
    second_started = threading.Event()
    parent_order: list[str] = []
    lock = threading.Lock()

    class _FakeAgent:
        def __init__(self):
            self.virtual_root = root
            self.journal = journal
            self.journal_lock = threading.Lock()
            self.search_start_time = None
            self.metric_maximize = True
            self.scfg = SimpleNamespace(
                num_drafts=2,
                num_improves=5,
                explore_switch_start=0.5,
                explore_switch_end=0.7,
                min_exploration_weight=0.2,
                branch_fusion_trigger_prob=0.0,
            )
            self.acfg = SimpleNamespace(
                steps=2,
                time_limit=3600,
                use_aggregation=False,
                branch_fusion_trigger_prob=0.0,
                decay=SimpleNamespace(
                    phase_ratios=(0.5, 0.8),
                    exploration_constant=1.414,
                    alpha=0.01,
                    lower_bound=0.7,
                ),
            )
            self.cfg = SimpleNamespace(agent=self.acfg)
            self.branch_all_nodes = {d.branch_id: [d] for d in drafts}
            self.fusion_draft_count = 0
            self.max_fusion_drafts = 0
            self.current_step = 0

        def is_root(self, node):
            return node is root

        def step(self, *, exec_callback, node, execute_immediately=False, force_root=False):
            with lock:
                parent_order.append(node.plan)
            child = SearchNode(parent=node, plan=f"child-of-{node.plan}", code="y=2", stage="improve")
            child.pending_execution = True
            return child

        def execute_deferred_candidate(self, node, exec_callback):
            wait_first = False
            with lock:
                if not first_started.is_set():
                    first_started.set()
                    wait_first = True
            if wait_first:
                assert release_first.wait(timeout=5.0), "first candidate did not unblock"
            else:
                second_started.set()
                release_first.set()
            return ExecutionResult(term_out=["ok"], exec_time=0.01, exc_type=None, exc_info={}, exc_stack=[])

        def finalize_deferred_node(self, node, exe_res):
            node.pending_execution = False
            node.is_buggy = False
            node.exec_time = exe_res.exec_time
            node.metric = MetricValue(0.45, maximize=True)
            with self.journal_lock:
                self.journal.append(node)
            return node

    fake_agent = _FakeAgent()
    cfg = SimpleNamespace(
        workspace_dir=tmp_path,
        agent=SimpleNamespace(
            steps=2,
            initial_drafts=0,
            time_limit=3600,
            search=SimpleNamespace(parallel_search_num=2, num_drafts=2, num_improves=5),
        ),
    )
    interpreter = SimpleNamespace(max_parallel_run=2)
    result = run_decoupled_supply(
        agent=fake_agent,
        interpreter=interpreter,
        cfg=cfg,
        exec_callback=lambda *a, **k: None,
        save_run=lambda *a, **k: None,
    )
    assert result.executed == 2
    assert second_started.is_set(), f"second branch starved while first ran; parents={parent_order}"
    assert parent_order == ["d0", "d1"] or sorted(parent_order) == ["d0", "d1"]
    assert all(not d.lock for d in drafts)


def test_run_candidate_timeout_forces_kill_and_rm(tmp_path: Path, monkeypatch):
    import subprocess as _sp
    from localml_scheduler.execution import candidate_container as cc

    script = tmp_path / "cand.py"
    script.write_text("print('hi')\n", encoding="utf-8")
    policy = SimpleNamespace(
        docker_executable="docker",
        docker_command=lambda node_id, s, candidate_env=None: ["docker", "run", str(s)],
    )

    class _FakePipe:
        def __init__(self):
            self._r, self._w = os.pipe()
        def fileno(self):
            return self._r
        def close(self):
            for fd in (self._r, self._w):
                try:
                    os.close(fd)
                except OSError:
                    pass

    class _FakeProc:
        def __init__(self):
            self.pid = 999999
            self.returncode = None
            self.stdout = _FakePipe()
            self.stderr = _FakePipe()
        def poll(self):
            return self.returncode
        def wait(self, timeout=None):
            self.returncode = 124
            return 124

    monkeypatch.setattr(cc.subprocess, "Popen", lambda *a, **k: _FakeProc())
    monkeypatch.setattr(cc.os, "killpg", lambda *a, **k: None)
    calls = []
    ps_checks = {"n": 0}

    def _fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        sub = cmd[1] if len(cmd) > 1 else ""
        if sub == "stop":
            raise _sp.TimeoutExpired(cmd, timeout=10)
        if sub == "ps":
            ps_checks["n"] += 1
            out = f"lightning-candidate-{'a' * 32}\n" if ps_checks["n"] == 1 else ""
            return SimpleNamespace(returncode=0, stdout=out, stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(cc.subprocess, "run", _fake_run)
    res = cc.run_candidate(policy, "a" * 32, script, timeout_seconds=0.05)
    assert res.timed_out is True
    assert res.exit_code == 124
    subcommands = [c[1] for c in calls]
    assert "kill" in subcommands
    assert "rm" in subcommands


def test_v511_operator_resource_hold_and_recovery_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import time
    import localml_scheduler.scheduler.adaptive_fifo_v511 as af511
    import localml_scheduler.scheduler.v511_production_admission as admission_mod
    import localml_scheduler.scheduler.v511_production_bridge as bridge_mod
    from localml_scheduler.domain import PackingSpec, TrainingJob
    from localml_scheduler.scheduler.v511_production_admission import ResourceSnapshot
    from localml_scheduler.scheduler.v511_production_bridge import V511ProductionBridge

    real_mono, real_time = time.monotonic, time.time
    offset = {"dt": 0.0}
    fake_time = SimpleNamespace(
        monotonic=lambda: real_mono() + offset["dt"],
        time=lambda: real_time() + offset["dt"],
        perf_counter=time.perf_counter,
    )
    monkeypatch.setattr(af511, "time", fake_time)
    monkeypatch.setattr(admission_mod, "time", fake_time)
    monkeypatch.setattr(bridge_mod, "time", fake_time)

    state_dir = tmp_path / "bridge"
    bridge = V511ProductionBridge(
        campaign_id="test-recovery",
        state_dir=state_dir,
        gpu_name="NVIDIA A100 80GB PCIe",
    )
    assert bridge.controller.admission_limit == 5

    jobs = []
    for seq in range(1, 7):
        j = TrainingJob.create(
            runner_target="builtins.print",
            baseline_model_id=f"m{seq}",
            baseline_model_path=__file__,
            packing=PackingSpec(eligible=True, backend_allowlist=["cuda_process"]),
        )
        j.job_id = f"job-{seq}"
        j.queue_sequence = seq
        j.metadata["placement_backend"] = "cuda_process"
        jobs.append(j)

    bridge.observe(
        queued=jobs,
        active=[],
        gpu_sample={"used_mib": 1000, "total_mib": 81920},
        hardware_key="a100-pcie-80gb",
        terminal_job_ids=set(),
    )
    for i in range(4):
        bridge.on_worker_launched(jobs[i].job_id)

    offset["dt"] += 1.0
    bridge.observe(
        queued=jobs[4:],
        active=jobs[:4],
        gpu_sample={"used_mib": 68000, "total_mib": 81920},
        hardware_key="a100-pcie-80gb",
        terminal_job_ids=set(),
    )

    probe_hold = bridge.inspect_operator_resource_limit(
        queued=jobs[4:],
        active=jobs[:4],
        snapshot=ResourceSnapshot(68000, 81920, 10000, 257573, fake_time.monotonic()),
        max_parallel=5,
        hardware_key="a100-pcie-80gb",
        packing_backend="cuda_process",
        backend_available={"exclusive": True, "cuda_process": True},
        trusted_reservations={},
        opaque_envelope_mib=(10000, 8192),
    )
    assert probe_hold.reason == "operator_envelope_exceeds_budget"
    assert bridge.observe_operator_resource_hold(probe_hold) is True
    assert bridge.controller.admission_limit == 4
    assert bridge.controller._resource_cap_ceiling == 5

    # Disk persistence across reload preserves _resource_cap_ceiling
    reloaded = V511ProductionBridge(
        campaign_id="test-recovery",
        state_dir=state_dir,
        gpu_name="NVIDIA A100 80GB PCIe",
    )
    assert reloaded.controller.admission_limit == 4
    assert reloaded.controller._resource_cap_ceiling == 5

    # Recovery rejected before _resource_veto_until expires
    offset["dt"] += 10.0
    reloaded.observe(
        queued=jobs[4:],
        active=jobs[:4],
        gpu_sample={"used_mib": 10000, "total_mib": 81920},
        hardware_key="a100-pcie-80gb",
        terminal_job_ids=set(),
    )
    probe_free = reloaded.inspect_operator_resource_limit(
        queued=jobs[4:],
        active=jobs[:4],
        snapshot=ResourceSnapshot(10000, 81920, 10000, 257573, fake_time.monotonic()),
        max_parallel=5,
        hardware_key="a100-pcie-80gb",
        packing_backend="cuda_process",
        backend_available={"exclusive": True, "cuda_process": True},
        trusted_reservations={},
        opaque_envelope_mib=(10000, 8192),
    )
    assert probe_free.allowed is True
    assert reloaded.observe_operator_resource_recovery(probe_free) is False

    # After veto TTL + dwell expires, concurrency recovers back to 5
    offset["dt"] += reloaded.controller.options.evidence_ttl_seconds + reloaded.controller.options.dwell_seconds + 1.0
    reloaded.observe(
        queued=jobs[4:],
        active=jobs[:4],
        gpu_sample={"used_mib": 10000, "total_mib": 81920},
        hardware_key="a100-pcie-80gb",
        terminal_job_ids=set(),
    )
    probe_free2 = reloaded.inspect_operator_resource_limit(
        queued=jobs[4:],
        active=jobs[:4],
        snapshot=ResourceSnapshot(10000, 81920, 10000, 257573, fake_time.monotonic()),
        max_parallel=5,
        hardware_key="a100-pcie-80gb",
        packing_backend="cuda_process",
        backend_available={"exclusive": True, "cuda_process": True},
        trusted_reservations={},
        opaque_envelope_mib=(10000, 8192),
    )
    assert reloaded.observe_operator_resource_recovery(probe_free2) is True
    assert reloaded.controller.admission_limit == 5
    assert reloaded.controller._resource_cap_ceiling is None


def test_result_parse_fast_path_skips_llm_on_exception_without_csv(tmp_path: Path, monkeypatch):
    from agents import result_parse_agent
    from utils.metric import WorstMetricValue

    (tmp_path / "submission").mkdir()
    agent = SimpleNamespace(
        cfg=SimpleNamespace(workspace_dir=tmp_path, data_dir=tmp_path, exp_id="google-quest-challenge"),
        acfg=SimpleNamespace(
            use_global_memory=False,
            check_data_leakage=False,
            feedback=SimpleNamespace(model="m", temp=1.0),
        ),
        metric_maximize=True,
        task_desc="test task",
        global_memory=None,
    )
    monkeypatch.setattr(result_parse_agent, "query", lambda *a, **k: (_ for _ in ()).throw(AssertionError("LLM query should not be called")))

    node = SearchNode(parent=None, plan="test", code="print(1)", stage="draft")
    res = ExecutionResult(term_out=["Traceback...", "ValueError: tiktoken missing"], exec_time=12.3, exc_type="ValueError", exc_info={}, exc_stack=[])
    parsed = result_parse_agent.run(agent, node, res)
    assert parsed.is_buggy is True
    assert isinstance(parsed.metric, WorstMetricValue)
    assert parsed.metric.value is None
    assert "ValueError" in parsed.analysis
    assert "tiktoken missing" in parsed.analysis


def test_is_offline_hub_cache_miss_helper():
    from model_preflight.execution.startup_pipeline import _is_offline_hub_cache_miss

    class LocalEntryNotFoundError(OSError):
        pass

    assert _is_offline_hub_cache_miss(LocalEntryNotFoundError("not cached")) is True
    assert _is_offline_hub_cache_miss(OSError("Cannot find the requested files in the cached path and offline mode is enabled")) is True
    assert _is_offline_hub_cache_miss(ValueError("`tiktoken` is required to read a `tiktoken` file")) is False
    assert _is_offline_hub_cache_miss(PermissionError("network access is disabled by Model Preflight")) is False


def test_v3_manifest_normalizes_dynamic_seq_shapes_and_resource_limits(tmp_path: Path):
    work = tmp_path / "work"
    inp = work / "input"
    inp.mkdir(parents=True)
    for name in ("train.csv", "test.csv", "sample_submission.csv"):
        (inp / name).write_text("id,col\n1,0.5\n", encoding="utf-8")

    src_dir = work / "scheduler_sources" / "seq1"
    src_dir.mkdir(parents=True)
    py_src = src_dir / "runfile.py"
    code = """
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
        'features': {
            'input_ids': {'shape': ['batch', 512], 'dtype': 'int64'},
            'attention_mask': {'shape': ['B', 512], 'dtype': 'int64'},
            'meta': {'shape': ['batch', 8], 'dtype': 'float32'},
        },
        'target': {'shape': ['batch', 30], 'dtype': 'float32', 'convention': 'regression'},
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
"""
    py_src.write_text(code, encoding="utf-8")
    manifest_path, meta = build_v3_manifest(
        source_path=py_src,
        code=code,
        node_id="seq1",
        task_name="google-quest-challenge",
        data_dir=inp,
        run_wd=work,
        target_gpu_name="NVIDIA A100-80GB",
    )
    assert manifest_path is not None and not meta.get("contract_issues")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    feats = manifest["submission"]["inputs"]["features"]
    assert feats["input_ids"]["shape"] == ["batch", None]
    assert feats["attention_mask"]["shape"] == ["batch", None]
    assert feats["meta"]["shape"] == ["batch", 8]
    assert manifest["execution"]["maximum_cpu_memory_mb"] == 12288
    assert manifest["execution"]["maximum_processes"] == 512


def test_merged_code_quality_db_blocks_bad_candidate_and_feeds_code_review(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from agents import code_review_agent

    work = tmp_path / "work"
    inp = work / "input"
    inp.mkdir(parents=True)
    for name in ("train.csv", "test.csv", "sample_submission.csv"):
        (inp / name).write_text("id,col\n1,0.5\n", encoding="utf-8")

    src_dir = work / "scheduler_sources" / "bad_bce"
    src_dir.mkdir(parents=True)
    py_src = src_dir / "runfile.py"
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
        'target': {'shape': ['batch', 30], 'dtype': 'float32', 'convention': 'regression'},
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
def collate(samples, context): return {'features': {'x': torch.zeros(len(samples), 8)}, 'target': torch.zeros(len(samples), 30)}
def model(context): return nn.Linear(8, 30)
def optimizer(model, context): return torch.optim.AdamW(model.parameters(), lr=1e-3)
def forward(model, batch, context): return model(batch['features']['x'])
def loss(outputs, batch, context):
    crit = nn.BCELoss()
    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
        return crit(outputs, batch['target'])
def train(state, context): pass
"""
    py_src.write_text(bad_code, encoding="utf-8")
    manifest_path, meta = build_v3_manifest(
        source_path=py_src,
        code=bad_code,
        node_id="bad_bce",
        task_name="google-quest-challenge",
        data_dir=inp,
        run_wd=work,
        target_gpu_name="NVIDIA A100-80GB",
    )
    assert manifest_path is not None and not meta.get("contract_issues")
    report = mp_check(manifest_path)
    stage_map = {s.name: s for s in report.stages}
    assert stage_map["static_source"].status is StageStatus.FAIL
    assert stage_map["startup"].status is StageStatus.SKIPPED
    assert report.overall_status.value == "FAIL"
    assert report.gpu_submission_recommended is False
    hwk_diags = [d for d in report.diagnostics if d.code == "HWK_AMP_BCE001"]
    assert hwk_diags and hwk_diags[0].evidence.get("fix_hint")

    captured = {}

    def _fake_query(system_message, **kwargs):
        captured["prompt"] = system_message
        return {"needs_revision": False, "summary": "ok"}

    monkeypatch.setattr(code_review_agent, "query", _fake_query)
    fake_agent = SimpleNamespace(
        task_desc="test",
        cfg=SimpleNamespace(exec=SimpleNamespace(timeout=600), pretrain_model_dir=""),
        acfg=SimpleNamespace(use_diff_mode=True, code=SimpleNamespace(model="m", temp=0.0)),
    )
    fake_node = SearchNode(parent=None, plan="test", code=bad_code, stage="draft")
    startup_failure = {
        "checker_status": "FAIL",
        "diagnostics": [d.to_dict() for d in hwk_diags],
    }
    code_review_agent.run(fake_agent, fake_node, static_report={"startup_failure": startup_failure})
    failure_lines = captured["prompt"]["Instructions"]["Confirmed CPU startup failure"]
    assert any("HWK_AMP_BCE001" in line and "BCEWithLogitsLoss" in line for line in failure_lines)


def test_sqlite_store_submit_job_assigns_unique_queue_sequences_concurrently(tmp_path: Path):
    from concurrent.futures import ThreadPoolExecutor
    from localml_scheduler.config import SchedulerSettings
    from localml_scheduler.domain import PackingSpec, TrainingJob
    from localml_scheduler.storage.sqlite_store import SQLiteStateStore

    settings = SchedulerSettings(runtime_root=tmp_path / "runtime")
    store = SQLiteStateStore(settings)

    def _submit(i: int) -> int:
        job = TrainingJob.create(
            runner_target="builtins.print",
            baseline_model_id=f"m-{i}",
            baseline_model_path=__file__,
            packing=PackingSpec(eligible=True),
        )
        return store.submit_job(job).queue_sequence

    with ThreadPoolExecutor(max_workers=6) as pool:
        seqs = list(pool.map(_submit, range(12)))
    assert sorted(seqs) == list(range(1, 13))


def test_mlevolve_executor_honors_v511_parallel_cap(tmp_path: Path, monkeypatch):
    import threading
    from engine.executor import Interpreter

    captured = {}

    class _FakeClient:
        def __init__(self, settings):
            captured["settings"] = settings

        def scheduler_service_active(self):
            return True

    import localml_scheduler.client as _client_mod
    monkeypatch.setattr(_client_mod, "SchedulerClient", _FakeClient)

    cfg = SimpleNamespace(
        workspace_dir=tmp_path,
        data_dir=tmp_path,
        exp_name="cap-test",
        exec=SimpleNamespace(max_parallel_run=5, timeout=600),
    )
    ex = Interpreter.__new__(Interpreter)
    ex.cfg = cfg
    ex.working_dir = tmp_path
    ex.max_parallel_run = 5
    ex.timeout = 600
    ex.predictor_enabled = False
    ex.hwkd_enabled = False
    ex._scheduler_lock = threading.Lock()
    ex._scheduler_client = None
    ex._scheduler_service = None

    monkeypatch.setenv("LIGHTNING_SCHEDULER_DECISION_MODE", "adaptive_fifo_v511")
    monkeypatch.setenv("LIGHTNING_V511_CAMPAIGN_ID", "cap-test-camp")
    monkeypatch.setenv("LIGHTNING_V511_PARALLEL_CAP", "3")
    monkeypatch.setenv("LIGHTNING_V511_PAIRED_TRAINING_EVIDENCE", "")
    monkeypatch.setenv("LIGHTNING_V511_OPAQUE_GPU_MIB", "")
    monkeypatch.setenv("LIGHTNING_V511_OPAQUE_HOST_MIB", "")
    monkeypatch.setenv("LIGHTNING_SCHEDULER_PACKING_BACKEND", "")
    monkeypatch.setenv("LIGHTNING_TARGET_GPU_NAME", "NVIDIA A10")
    ex._ensure_scheduler_client()
    assert captured["settings"].gpu_scheduler.parallel_job_cap == 3

    ex._scheduler_client = None
    monkeypatch.setenv("LIGHTNING_V511_PARALLEL_CAP", "")
    ex._ensure_scheduler_client()
    assert captured["settings"].gpu_scheduler.parallel_job_cap == 5


def test_impl_guideline_v3_covers_all_eight_tasks(tmp_path: Path, monkeypatch):
    import time
    from agents.prompts.impl_guideline import get_impl_guideline_from_agent

    monkeypatch.setenv("LIGHTNING_PREFLIGHT_V3", "1")
    monkeypatch.setenv("LIGHTNING_PLUGINS", "preflight")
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
        agent = SimpleNamespace(
            acfg=SimpleNamespace(time_limit=3600, steps=50, expose_prediction=False, k_fold_validation=0),
            cfg=SimpleNamespace(
                exec=SimpleNamespace(timeout=600),
                pretrain_model_dir="",
                data_dir=str(tmp_path / task_id / "prepared" / "public"),
            ),
            start_time=time.time(),
            current_step=0,
            journal=None,
        )
        lines = get_impl_guideline_from_agent(agent)["Implementation guideline"]
        joined = "\n".join(lines)
        assert "num_classes" in joined
        assert "validation_metric(predictions, batch, context)" in joined
        assert "SUB004" in joined
        assert f"For {task_id}," in joined, f"Missing task line for {task_id}"
        assert expected_marker in joined, f"Missing {expected_marker!r} for {task_id}"


def test_discard_deferred_candidate_records_bounded_preflight_feedback():
    import threading
    from engine.agent_search import AgentSearch
    from engine.executor import ExecutionResult
    from engine.search_node import Journal

    journal = Journal()
    parent = SearchNode(parent=None, plan="parent plan", code="x=1", stage="draft")
    parent.is_buggy = False
    parent.visits = 1
    parent.total_reward = 0.5
    agent = AgentSearch.__new__(AgentSearch)
    agent.journal = journal
    agent._preflight_attempts_lock = threading.Lock()
    agent._preflight_attempts = {}

    for idx in range(10):
        child = SearchNode(parent=parent, plan=f"try deepset squad2 #{idx}", code="y=2", stage="improve")
        child.pending_execution = True
        parent.add_expected_child_count()
        rejected = ExecutionResult(
            term_out=[
                "Preflight v3 rejected candidate (FAIL): /tmp/decision_v3.json",
                "availability checks alone do not establish a CPU startup defect; CUDA execution remains untested",
                f"dataset raised ValueError: `tiktoken` is required to read a `tiktoken` file (#{idx}).",
                f"dataset raised ValueError: `tiktoken` is required to read a `tiktoken` file (#{idx}).",
            ],
            exec_time=0.0,
            exc_type="PreflightRejected",
            exc_info={"scheduler_started": False},
            exc_stack=[],
        )
        agent.discard_deferred_candidate(child, rejected)

    assert len(parent.children) == 0
    assert len(journal.nodes) == 0
    assert len(parent.preflight_rejection_notes) == 8
    mem = parent.fetch_child_memory()
    assert "8 preflight rejected" in mem
    assert "tiktoken" in mem
    assert "#9" in mem
    assert "#0" not in mem
    assert "availability checks alone do not establish" not in mem
    assert "Preflight v3 rejected candidate" not in mem
    from utils.serialize import dumps_json
    import json as _json
    journal.append(parent)
    serialized = _json.loads(dumps_json(journal))
    assert len(serialized["nodes"][0]["preflight_rejection_notes"]) == 8
