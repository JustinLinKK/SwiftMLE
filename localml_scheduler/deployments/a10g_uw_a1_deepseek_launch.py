"""Launch A1's UW-Madison DeepSeek campaign after the verified Cassava handoff.

Run on AWS-A10G-1 only. The local 50-node archive gate, Docker import smoke,
and public two-epoch service smoke must have passed before invoking this file.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sqlite3
import stat
import subprocess
import tempfile
import time
from urllib.request import urlopen


PROJECT = Path("/mnt/lightning-agent")
FUTURE = PROJECT / ".cache/source_staging/campaign_20261028_uw_future_v2"
HOST = "AWS-A10G-1"
PREDECESSOR = "lightning-a1-cassava-mlevolve-gpt6-full-campaign50_20261028_030613"
PREDECESSOR_ROOT = (
    PROJECT / ".cache/freesound-extracted/.lightning-run-storage/mlevolve_cassava_full_campaign"
    / "cassava_mlevolve_gpt6_a10g1_full_campaign50_20261028_030613"
)
TOKEN_SOURCE = "lightning-a1-cassava-mlevolve-deepseek-full-campaign50_20261027_222923"
FORMAT_SERVICE = "lightning-uw-format-campaign-a1-20261028_1035"
MODEL_CACHE_SOURCE = (
    PROJECT / ".cache/candidate_model_cache"
    / "cassava_mlevolve_gpt6_a10g1_full_campaign50_20261028_030613"
)


def _inspect(name: str) -> dict:
    return json.loads(subprocess.check_output(["docker", "inspect", name], text=True))[0]


def _verify_predecessor() -> None:
    state = _inspect(PREDECESSOR)["State"]
    if state["Running"] or state["ExitCode"] != 0:
        raise RuntimeError("Cassava predecessor did not exit naturally")
    db = sqlite3.connect(f"file:{PREDECESSOR_ROOT / 'direct_admission.sqlite'}?mode=ro", uri=True)
    with db:
        rows = db.execute("select job_id,event from lifecycle order by sequence").fetchall()
        starts = {job for job, event in rows if event == "started"}
        terminals = {job for job, event in rows if event in {"completed", "failed"}}
        reservations = db.execute("select count(*) from reservations").fetchone()[0]
    journals = list(PREDECESSOR_ROOT.glob("*_cassava-leaf-disease-classification_mlevolve_gpt6_a10g1_full_campaign50/logs/journal.json"))
    if len(journals) != 1:
        raise RuntimeError("Cassava predecessor journal is missing or ambiguous")
    nodes = json.loads(journals[0].read_text(encoding="utf-8"))["nodes"]
    journal_ids = {str(node["id"]) for node in nodes if node.get("stage") != "root"}
    if len(starts) != 50 or starts != terminals or reservations or not starts <= journal_ids:
        raise RuntimeError("Cassava predecessor lacks 50 matched evaluated candidates")


def _relay_token() -> str:
    source = _inspect(TOKEN_SOURCE)
    if source["State"]["Running"] or source["State"]["ExitCode"] != 0:
        raise RuntimeError("scoped DeepSeek source controller did not finish")
    labels = source["Config"]["Labels"]
    if any(labels.get(key) != value for key, value in {
        "lightning.agent": "MLEvolve", "lightning.model": "deepseek-flash",
        "lightning.task": "cassava-leaf-disease-classification",
    }.items()):
        raise RuntimeError("scoped DeepSeek source identity differs")
    values = dict(item.split("=", 1) for item in source["Config"]["Env"] if "=" in item)
    token = values.get("DEEPSEEK_API_KEY", "")
    if len(token) < 12:
        raise RuntimeError("scoped DeepSeek relay token is unavailable")
    with urlopen("http://127.0.0.1:8001/health", timeout=5) as response:
        if response.status != 200 or json.load(response).get("status") != "ready":
            raise RuntimeError("DeepSeek relay is not ready")
    return token


def _verify_format_service() -> None:
    service = _inspect(FORMAT_SERVICE)
    if (not service["State"]["Running"]
            or service["Config"]["Labels"].get("lightning.role") != "public-format-service"):
        raise RuntimeError("public UW format service is not running")
    with urlopen("http://127.0.0.1:5006/health", timeout=5) as response:
        if response.status != 200 or json.load(response).get("status") != "running":
            raise RuntimeError("public UW format service is unhealthy")


def _wait_socket(process: subprocess.Popen, path: Path) -> None:
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError("run-specific support service exited before opening its socket")
        if path.is_socket():
            if stat.S_IMODE(path.stat().st_mode) != 0o600:
                raise RuntimeError("run-specific support socket is not private")
            return
        time.sleep(0.1)
    raise RuntimeError("run-specific support service did not open its socket")


def _final_overlap_check(checker_pid: int, runner_pid: int) -> None:
    names = subprocess.check_output(["docker", "ps", "--format", "{{.Names}}"], text=True).splitlines()
    if any(name.startswith("lightning-candidate-") or "campaign50" in name for name in names):
        raise RuntimeError("competing controller or candidate appeared")
    if subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True,
    ).strip():
        raise RuntimeError("GPU became occupied before controller launch")
    markers = ("candidate_runner_service.py", "Preflight_checker.staged_service serve",
               "localml_scheduler.execution.worker_entry", "rsync --server", "rclone ")
    for line in subprocess.check_output(["ps", "-eo", "pid=,args="], text=True).splitlines():
        parts = line.split(maxsplit=1)
        if len(parts) == 2 and int(parts[0]) not in {os.getpid(), checker_pid, runner_pid}:
            if any(marker in parts[1] for marker in markers):
                raise RuntimeError("competing worker or transfer appeared")


def launch() -> dict:
    if (os.getuid(), os.getgid()) != (1000, 1000) or not FUTURE.is_dir():
        raise RuntimeError("launch requires the project owner and isolated source stage")
    import localml_scheduler.deployments as deployments

    deployments.__path__ = [str(FUTURE / "localml_scheduler/deployments"),
                            *deployments.__path__]
    from localml_scheduler.deployments import a10g_uw_campaign_mounts as source_mounts
    if (Path(source_mounts.__file__).resolve()
            != FUTURE / "localml_scheduler/deployments/a10g_uw_campaign_mounts.py"
            or source_mounts.FUTURE != FUTURE):
        raise RuntimeError("UW launch loaded the wrong staged source mounts")
    from localml_scheduler.deployments.a10g_uw_campaign_commands import (
        MODEL_CACHE, RUNS, TASK, candidate_runner_args, checker_service_args,
        checker_service_environment, controller_args, controller_environment,
        verify_pinned_inputs,
    )
    from localml_scheduler.deployments.a10g_uw_host_readiness import collect, verify

    _verify_predecessor()
    verify(HOST, collect(), memory_budget_mb=19_500)
    verify_pinned_inputs(HOST)
    _verify_format_service()
    token = _relay_token()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_id = f"{TASK}_mlevolve_deepseek_a10g1_full_campaign50_{stamp}"
    name = f"lightning-a1-uw-madison-mlevolve-deepseek-full-campaign50-{stamp}"
    run_root = RUNS / "mlevolve_uw_full_campaign" / run_id
    model_cache = MODEL_CACHE / run_id
    if run_root.exists() or run_root.is_symlink() or model_cache.exists() or model_cache.is_symlink():
        raise RuntimeError("new UW run or model cache already exists")
    run_root.mkdir(mode=0o770, parents=True)
    for folder in ("home", "torch", "xdg", "hf", "logs", "workspaces"):
        (run_root / folder).mkdir(mode=0o770)
    if MODEL_CACHE_SOURCE.is_symlink() or not MODEL_CACHE_SOURCE.is_dir():
        raise RuntimeError("previous public model cache is missing or linked")
    shutil.copytree(MODEL_CACHE_SOURCE, model_cache, symlinks=True)
    runner_dir = Path(tempfile.mkdtemp(prefix="lightning-a1-uw-runner-", dir="/tmp"))
    checker_env = {key: os.environ[key] for key in ("PATH", "LANG", "LC_ALL") if key in os.environ}
    checker_env.update(checker_service_environment(run_root))
    with (run_root / "staged_service.log").open("xb") as log:
        checker = subprocess.Popen(
            checker_service_args(run_root, runner_dir, model_cache), cwd=PROJECT,
            env=checker_env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    _wait_socket(checker, runner_dir / "staged.sock")
    runner_env = {key: os.environ[key] for key in ("PATH", "LANG", "LC_ALL") if key in os.environ}
    runner_env.update({"PYTHONPATH": str(PROJECT), "PYTHONDONTWRITEBYTECODE": "1"})
    with (run_root / "runner.log").open("xb") as log:
        runner = subprocess.Popen(
            candidate_runner_args(HOST, "deepseek", run_root, runner_dir, model_cache,
                                  memory_budget_mb=19_500, fallback_peak_mb=19_000,
                                  memory_limit_gib=6),
            cwd=PROJECT, env=runner_env, stdin=subprocess.DEVNULL, stdout=log,
            stderr=subprocess.STDOUT, start_new_session=True,
        )
    _wait_socket(runner, runner_dir / "runner.sock")
    _final_overlap_check(checker.pid, runner.pid)
    _verify_predecessor()
    env = controller_environment(
        HOST, "deepseek", run_root, runner_dir, model_cache,
        memory_budget_mb=19_500, fallback_peak_mb=19_000,
        memory_limit_gib=6, deepseek_token=token,
    )
    args = controller_args(HOST, "deepseek", name, run_root, runner_dir, model_cache, env)
    required_builder_mount = (
        f"type=bind,src={FUTURE}/controller_packages/Agent/MLEvolve/engine,"
        f"dst={PROJECT}/Agent/MLEvolve/engine,readonly"
    )
    if required_builder_mount not in args:
        raise RuntimeError("UW controller is missing the staged fixture builder mount")
    command_env = {key: os.environ[key] for key in ("PATH", "LANG", "LC_ALL") if key in os.environ}
    command_env.update(env)
    container_id = subprocess.check_output(
        args, cwd=PROJECT, env=command_env, text=True, timeout=90,
    ).strip()
    inspection = _inspect(name)
    if (not container_id or not inspection["Id"].startswith(container_id)
            or not inspection["State"]["Running"]
            or inspection["Config"]["Labels"].get("owner") != "yufanwang"):
        raise RuntimeError("UW controller start is ambiguous; preserve all run evidence")
    state = {"controller": name, "container_id": container_id[:12],
             "run_root": str(run_root), "model_cache": str(model_cache),
             "runner_pid": runner.pid, "checker_pid": checker.pid,
             "runner_dir": str(runner_dir), "format_service": FORMAT_SERVICE,
             "max_parallel_run": 3, "memory_budget_mb": 19_500,
             "fallback_peak_mb": 19_000, "memory_limit_gib": 6}
    with (run_root / "launch_state.json").open("x", encoding="utf-8") as stream:
        json.dump(state, stream, sort_keys=True, indent=2)
        stream.write("\n")
    return state


if __name__ == "__main__":
    print(json.dumps(launch(), sort_keys=True))
