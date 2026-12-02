"""Construct the next full-plugin SETI Breakthrough Listen campaign; never start processes here.

The caller must first verify the 50-node Cassava predecessor, archive it, and
run the pinned SETI import, CPU checker and public-format service smokes.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from .a10g_seti_campaign_mounts import DIRECT, FUTURE, IMAGE, PROJECT, build_source_mounts


TASK = "seti-breakthrough-listen"
DATASET = PROJECT / ".cache/seti-breakthrough-listen/input"
OVERLAY = PROJECT / ".cache/future_baseline_overlay"
MODEL_CACHE = PROJECT / ".cache/candidate_model_cache"
RUNS = PROJECT / ".cache/freesound-extracted/.lightning-run-storage"
CONFIG = {
    "AWS-A10G-1": ("mlevolve", "Agent/MLEvolve/config/MLEvolve_config.yaml",
                    "91f96ea6e746af23f6ebfc0c37e690830d2f224a6b56881faeabe5c0369a76e2"),
    "AWS-A10G-2": ("mlmaster", "Agent/ML-Master/utils/ML-Master_config.yaml",
                    "fe7628f667d1d7dc4931e0369091c44d1f9cba143adba5858b8db0c68f1601be"),
}
PINNED_FILES = {
    DATASET / "train_labels.csv": "0af8e3f1f4662a12b752da3654c4b45593749f64f4c70c2374f7a37d1a4d5ed2",
    DATASET / "sample_submission.csv": "96db785e60ba7dfd928fa5d8a6f569c82438a25a04109bd676f65d8d56cdaf52",
    PROJECT / "HWKD/hwkg/graph.json": "e4de018c705141bbed537b1b553b32a6981132b61e4e4cdd5321fbed189be380",
    PROJECT / "PerfSeer-predictor/student/student_A10.pt":
        "c8ff7a02f0c6a2a12a3c8e3de5a0b8ea0d4958f2336f6d1987e81ebb2d3510a2",
}


def verify_pinned_inputs(host: str) -> None:
    """Check small public tables, configured agent and plugin artifacts."""
    if host not in CONFIG:
        raise ValueError("unknown campaign host")
    if DATASET.is_symlink() or not DATASET.is_dir() or OVERLAY.is_symlink() or not OVERLAY.is_dir():
        raise RuntimeError("public SETI data or dependency overlay is unavailable")
    files = dict(PINNED_FILES)
    files[PROJECT / CONFIG[host][1]] = CONFIG[host][2]
    for path, digest in files.items():
        if path.is_symlink() or not path.is_file():
            raise RuntimeError(f"missing pinned campaign input: {path}")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise RuntimeError(f"changed pinned campaign input: {path}")
    description = (DATASET / "description.md" if host == "AWS-A10G-1" else
                   PROJECT / f"Agent/ML-Master/dataset/full_instructions/{TASK}/full_instructions.txt")
    if description.is_symlink() or not description.is_file():
        raise RuntimeError("SETI task description is unavailable")
    build_source_mounts(host)


def _check_run(host: str, model: str, run_root: Path, runner_dir: Path,
               model_cache: Path) -> None:
    if host not in CONFIG or model not in {"deepseek", "gpt6"}:
        raise ValueError("unknown campaign host or model")
    agent = CONFIG[host][0]
    short = "a1" if host == "AWS-A10G-1" else "a2"
    parent = RUNS / ("mlevolve_seti_full_campaign" if short == "a1" else "mlmaster_seti_full_campaign")
    prefix = f"{TASK}_{agent}_{model}_{'a10g1' if short == 'a1' else 'a10g2'}_full_campaign50_"
    stamp = run_root.name.removeprefix(prefix)
    if (run_root.parent != parent or not run_root.name.startswith(prefix)
            or len(stamp) != 15 or stamp[8] != "_"
            or not (stamp[:8] + stamp[9:]).isdigit() or run_root.is_symlink()):
        raise ValueError("SETI run root does not match campaign identity")
    if (runner_dir.parent != Path("/tmp") or not runner_dir.name.startswith(f"lightning-{short}-seti-runner-")
            or runner_dir.is_symlink() or model_cache != MODEL_CACHE / run_root.name):
        raise ValueError("SETI runner or model-cache path does not match run")


def _memory(memory_budget_mb: int, fallback_peak_mb: int, memory_limit_gib: int) -> None:
    if (any(type(v) is not int for v in (memory_budget_mb, fallback_peak_mb, memory_limit_gib))
            or not 0 < fallback_peak_mb <= memory_budget_mb <= 23000
            or not 3 <= memory_limit_gib <= 12):
        raise ValueError("SETI memory policy must be an explicitly verified A10G budget")


def candidate_runner_args(host: str, model: str, run_root: Path, runner_dir: Path,
                          model_cache: Path, *, memory_budget_mb: int,
                          fallback_peak_mb: int, memory_limit_gib: int) -> list[str]:
    _check_run(host, model, run_root, runner_dir, model_cache)
    _memory(memory_budget_mb, fallback_peak_mb, memory_limit_gib)
    build_source_mounts(host)
    runner = DIRECT[host] / "localml_scheduler/execution/candidate_runner_service.py"
    if runner.is_symlink() or not runner.is_file():
        raise RuntimeError("pinned direct candidate runner is unavailable")
    return [
        "nohup", str(PROJECT / ".venv/bin/python"), "-P", str(runner),
        "--socket", str(runner_dir / "runner.sock"), "--image", IMAGE,
        "--project-root", str(PROJECT), "--run-root", str(run_root),
        "--dataset-root", str(DATASET), "--dataset-name", TASK,
        "--model-cache-root", str(model_cache), "--dependency-overlay", str(OVERLAY),
        "--gpu-device", "0", "--memory-limit", f"{memory_limit_gib}g",
        "--max-timeout-seconds", "600", "--max-parallel-run", "3",
        "--memory-budget-mb", str(memory_budget_mb),
        "--fallback-peak-mb", str(fallback_peak_mb),
    ]


def checker_service_args(run_root: Path, runner_dir: Path, model_cache: Path) -> list[str]:
    if runner_dir.parent != Path("/tmp") or not runner_dir.name.startswith("lightning-a"):
        raise ValueError("unexpected run-scoped checker socket directory")
    if model_cache != MODEL_CACHE / run_root.name:
        raise ValueError("checker model cache does not match run")
    return [
        "nohup", str(PROJECT / ".venv/bin/python"), "-P", "-m",
        "Preflight_checker.staged_service", "serve", "--socket", str(runner_dir / "staged.sock"),
        "--run-root", str(run_root), "--image", IMAGE, "--entrypoint", "python",
        "--timeout", "600", "--max-parallel", "1", "--worker-memory-mb", "2048",
        "--model-cache-root", str(model_cache),
    ]


def checker_service_environment(run_root: Path) -> dict[str, str]:
    """Select the future-only full checker package for the trusted CPU service."""
    if not run_root.name.startswith(TASK + "_") or run_root.is_symlink():
        raise ValueError("unexpected SETI checker run root")
    return {"PYTHONPATH": f"{FUTURE}:{PROJECT}", "PYTHONDONTWRITEBYTECODE": "1",
            "HOME": str(run_root / "home")}


def controller_environment(host: str, model: str, run_root: Path, runner_dir: Path,
                           model_cache: Path, *, memory_budget_mb: int,
                           fallback_peak_mb: int, memory_limit_gib: int,
                           deepseek_token: str | None = None,
                           gpt6_relay: dict[str, str] | None = None) -> dict[str, str]:
    _check_run(host, model, run_root, runner_dir, model_cache)
    _memory(memory_budget_mb, fallback_peak_mb, memory_limit_gib)
    agent = CONFIG[host][0]
    env = {
        "LIGHTNING_PLUGINS": "hwkd,predictor,preflight,scheduler",
        ("MLEVOLVE_CONFIG_FILE" if agent == "mlevolve" else "MLMASTER_CONFIG_FILE"):
            str(PROJECT / CONFIG[host][1]),
        "GRADING_SERVER_PORT": "5001",
        "LIGHTNING_CANDIDATE_RUNNER_SOCKET": "/run/runner/runner.sock",
        "LIGHTNING_CANDIDATE_RUN_ROOT": str(run_root),
        "LIGHTNING_PREFLIGHT_SPECULATIVE": "1",
        "LIGHTNING_PREFLIGHT_REQUIRE_STAGED_MANIFEST": "1",
        "LIGHTNING_PREFLIGHT_STAGED_IMAGE": IMAGE,
        "LIGHTNING_PREFLIGHT_STAGED_ENTRYPOINT": "python",
        "LIGHTNING_PREFLIGHT_STAGED_SOCKET": "/run/runner/staged.sock",
        "LIGHTNING_PREFLIGHT_STAGED_RUN_ROOT": str(run_root),
        "LIGHTNING_PREFLIGHT_STAGED_TIMEOUT": "600",
        "LIGHTNING_SCHEDULER_GPU": "0",
        "LIGHTNING_SCHEDULER_PACKING_BACKEND": "cuda_process",
        "LIGHTNING_DIRECT_FIRST_THREE": "1",
        "LIGHTNING_DIRECT_MEMORY_BUDGET_MB": str(memory_budget_mb),
        "LIGHTNING_DIRECT_FALLBACK_PEAK_MB": str(fallback_peak_mb),
        "LIGHTNING_PREDICTOR_ARTIFACT": str(PROJECT / "PerfSeer-predictor/student/student_A10.pt"),
        "MLEVOLVE_HWKG_GRAPH_PATH": str(PROJECT / "HWKD/hwkg/graph.json"),
        "MLEVOLVE_HWKG_GRAPH_SHA256": PINNED_FILES[PROJECT / "HWKD/hwkg/graph.json"],
        "MLEVOLVE_HWKG_HARDWARE_ID": "nvidia.ampere.a10g.aws",
        "HOME": str(run_root / "home"), "TORCH_HOME": str(run_root / "torch"),
        "XDG_CACHE_HOME": str(run_root / "xdg"), "HF_HOME": str(run_root / "hf"),
        "PYTHONPATH": f"{PROJECT / ('Agent/MLEvolve' if agent == 'mlevolve' else 'Agent/ML-Master')}:{PROJECT}",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    if agent == "mlevolve":
        env.update({
            "LIGHTNING_PREFLIGHT_ADAPTER_GUIDANCE": "1",
            "LIGHTNING_CANDIDATE_NODE_DIRECTORY": "1",
            "LIGHTNING_PARALLEL_INITIAL_DRAFTS": "1",
            "LIGHTNING_CANDIDATE_PYTHON_EXECUTABLE": "/opt/ai-venv/bin/python",
            "LIGHTNING_CANDIDATE_MEMORY_LIMIT_GIB": str(memory_limit_gib),
            "MLEVOLVE_HWKG_AUDIT_DIR": str(run_root / "hwkd_audit"),
        })
    else:
        env.update({
            "MLMASTER_SERIAL_GPU_EXECUTION": "0",
            "MLMASTER_BASELINE_EVENTS_FILE": str(run_root / "events.jsonl"),
        })
        env["PYTHONPATH"] = f"{PROJECT}:{PROJECT / 'Agent/ML-Master'}:{PROJECT / 'Agent/MLEvolve'}"
    if model == "deepseek":
        if not isinstance(deepseek_token, str) or not deepseek_token.strip() or gpt6_relay is not None:
            raise ValueError("DeepSeek needs only its scoped relay token")
        env["DEEPSEEK_API_KEY" if agent == "mlevolve" else "MLMASTER_LOCAL_RELAY_TOKEN"] = deepseek_token
    else:
        if deepseek_token is not None or not gpt6_relay:
            raise ValueError("GPT-6 needs only its scoped relay")
        from urllib.parse import urlsplit
        url = gpt6_relay.get("CODEX_RELAY_URL", "")
        token = gpt6_relay.get("CODEX_RELAY_TOKEN", "")
        parsed = urlsplit(url)
        if (parsed.scheme != "http" or parsed.hostname != "127.0.0.1" or not parsed.port
                or parsed.username or parsed.password or parsed.path not in {"", "/"}
                or parsed.query or parsed.fragment or not isinstance(token, str) or not token.strip()):
            raise ValueError("GPT-6 relay must be authenticated loopback")
        env.update({"CODEX_RELAY_URL": url, "CODEX_RELAY_TOKEN": token, "CODEX_HOME": ""})
    return env


def controller_args(host: str, model: str, name: str, run_root: Path,
                    runner_dir: Path, model_cache: Path, environment: dict[str, str]) -> list[str]:
    _check_run(host, model, run_root, runner_dir, model_cache)
    agent = CONFIG[host][0]
    short = "a1" if host == "AWS-A10G-1" else "a2"
    stamp = run_root.name.rsplit("_", 2)[-2] + "_" + run_root.name.rsplit("_", 1)[-1]
    expected = f"lightning-{short}-seti-{agent}-{model}-full-campaign50-{stamp}"
    if name != expected or environment.get("LIGHTNING_PLUGINS") != "hwkd,predictor,preflight,scheduler":
        raise ValueError("SETI controller name or plugin environment does not match run")
    if (environment.get("LIGHTNING_CANDIDATE_RUN_ROOT") != str(run_root)
            or environment.get("GRADING_SERVER_PORT") != "5001"
            or environment.get("LIGHTNING_DIRECT_FIRST_THREE") != "1"
            or environment.get("LIGHTNING_CANDIDATE_RUNNER_SOCKET") != "/run/runner/runner.sock"
            or environment.get("MLEVOLVE_CONFIG_FILE" if agent == "mlevolve" else "MLMASTER_CONFIG_FILE")
            != str(PROJECT / CONFIG[host][1])):
        raise ValueError("SETI controller environment does not match run")
    if model == "deepseek":
        required_auth = "DEEPSEEK_API_KEY" if agent == "mlevolve" else "MLMASTER_LOCAL_RELAY_TOKEN"
        if not environment.get(required_auth) or any(key in environment for key in
            ("CODEX_RELAY_URL", "CODEX_RELAY_TOKEN", "CODEX_HOME")):
            raise ValueError("SETI DeepSeek controller has mixed or absent model authentication")
    elif (not environment.get("CODEX_RELAY_URL") or not environment.get("CODEX_RELAY_TOKEN")
          or environment.get("CODEX_HOME") != ""
          or any(key in environment for key in ("DEEPSEEK_API_KEY", "MLMASTER_LOCAL_RELAY_TOKEN"))):
        raise ValueError("SETI GPT-6 controller has mixed or absent model authentication")
    mounts = [
        f"type=bind,src={PROJECT},dst={PROJECT},readonly",
        f"type=bind,src={DATASET},dst=/mnt/datasets/{TASK},readonly",
        f"type=bind,src={runner_dir},dst=/run/runner,readonly",
        f"type=bind,src={run_root},dst={run_root}",
        *build_source_mounts(host),
    ]
    if len(mounts) != len({mount.split("dst=", 1)[1].split(",", 1)[0] for mount in mounts}):
        raise RuntimeError("conflicting SETI controller mount destinations")
    args = [
        "docker", "run", "-d", "--name", name, "--label", "owner=yufanwang",
        "--label", f"lightning.agent={'MLEvolve' if agent == 'mlevolve' else 'ML-Master'}",
        "--label", "lightning.method=SwiftMLE",
        "--label", f"lightning.model={'deepseek-flash' if model == 'deepseek' else 'gpt-6-luna'}",
        "--label", f"lightning.task={TASK}", "--label", "lightning.config=campaign50",
        "--gpus", "device=0", "--network", "host", "--memory", "8g" if agent == "mlevolve" else "4g",
        "--shm-size", "512m", "--pids-limit", "512", "--read-only", "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges", "--ulimit", "nofile=32768:65536",
        "--user", "1000:1000", "--workdir", str(PROJECT / ('Agent/MLEvolve' if agent == 'mlevolve' else 'Agent/ML-Master')),
        "--tmpfs", "/tmp:rw,nosuid,nodev,size=1g,uid=1000,gid=1000",
    ]
    for mount in mounts:
        args.extend(("--mount", mount))
    for key in environment:
        args.extend(("--env", key))
    command = [
        "-u", str(PROJECT / ("Agent/MLEvolve/run.py" if agent == "mlevolve" else "Agent/ML-Master/main_mcts.py")),
        f"data_dir=/mnt/datasets/{TASK}", "dataset_dir=/mnt/datasets",
        (f"desc_file=/mnt/datasets/{TASK}/description.md" if agent == "mlevolve" else
         f"desc_file={PROJECT}/Agent/ML-Master/dataset/full_instructions/{TASK}/full_instructions.txt"),
        f"log_dir={run_root if agent == 'mlevolve' else run_root / 'logs'}",
        f"workspace_dir={run_root if agent == 'mlevolve' else run_root / 'workspaces'}",
        f"exp_name={TASK}_{agent}_{model}_{'a10g1' if short == 'a1' else 'a10g2'}_full_campaign50",
    ]
    if agent == "mlevolve":
        command.extend((f"exp_id={TASK}", f"torch_hub_dir={run_root}/torch/hub",
                        f"agent.memory_embedding_model_path={PROJECT}/.cache/models/bge-base-en-v1.5"))
    if model == "gpt6" or agent == "mlmaster":
        command.extend((f"agent.code.model={'gpt-6-luna' if model == 'gpt6' else 'deepseek-flash'}",
                        f"agent.feedback.model={'gpt-6-luna' if model == 'gpt6' else 'deepseek-flash'}"))
    if model == "deepseek" and agent == "mlmaster":
        command.extend(("agent.code.api_key=${oc.env:MLMASTER_LOCAL_RELAY_TOKEN}",
                        "agent.feedback.api_key=${oc.env:MLMASTER_LOCAL_RELAY_TOKEN}"))
    command.extend(("start_cpu_id=0", "cpu_number=4"))
    return [*args, "--entrypoint", str(PROJECT / ".venv/bin/python"), IMAGE, *command]
