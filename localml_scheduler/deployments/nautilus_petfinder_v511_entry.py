"""Nautilus single-GPU entrypoints for a Petfinder v5.1.1 DeepSeek campaign.

Run ``relay`` in a CPU sidecar with the provider key. Run ``worker`` in the
single-GPU container without that key. The worker owns the scheduler service;
it starts a separate agent process which reads only the relay-scoped token.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import secrets
import stat
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen


AGENT_ENTRY = {
    "mlevolve": Path("Agent/MLEvolve/run.py"),
    "mlmaster": Path("Agent/ML-Master/main_mcts.py"),
}
AGENT_ROOT = {
    "mlevolve": Path("Agent/MLEvolve"),
    "mlmaster": Path("Agent/ML-Master"),
}
TOKEN_RE = re.compile(r"[0-9a-f]{64}\Z")
CAMPAIGN_RE = re.compile(r"[A-Za-z0-9_-]{8,100}\Z")


def _require_campaign(value: str) -> str:
    if not CAMPAIGN_RE.fullmatch(value):
        raise ValueError("invalid campaign identity")
    return value


def _require_token_file(path: Path) -> str:
    file_stat = path.lstat()
    if not stat.S_ISREG(file_stat.st_mode) or file_stat.st_mode & 0o077:
        raise PermissionError("relay token file is accessible outside its owner")
    value = path.read_text(encoding="ascii").strip()
    if not TOKEN_RE.fullmatch(value):
        raise ValueError("invalid relay token")
    return value


def _expected_runtime_root(args: argparse.Namespace) -> Path:
    """Match the two agents' config loaders before starting a worker service."""
    from omegaconf import OmegaConf

    cfg = OmegaConf.merge(
        OmegaConf.load(args.config), OmegaConf.from_dotlist(args.config_overrides)
    )
    exp_name = str(cfg.exp_name or "")
    if not exp_name or not str(cfg.workspace_dir):
        raise ValueError("fresh run name and workspace root are required")
    workspace_top = Path(str(cfg.workspace_dir)).resolve()
    if args.agent == "mlevolve":
        exp_name = f"{args.stamp}_{exp_name}"
        if workspace_top == Path(str(cfg.log_dir)).resolve():
            return workspace_top / exp_name / "workspace" / "scheduler_runtime"
        return workspace_top / exp_name / "scheduler_runtime"
    return workspace_top / exp_name / "working" / "scheduler_runtime"


def _prepare_run_layout(args: argparse.Namespace) -> None:
    """Keep agent logs private while allowing lower-privilege candidate output."""
    from omegaconf import OmegaConf

    cfg = OmegaConf.merge(
        OmegaConf.load(args.config), OmegaConf.from_dotlist(args.config_overrides)
    )
    log_top = Path(str(cfg.log_dir)).resolve()
    workspace_top = Path(str(cfg.workspace_dir)).resolve()
    if log_top == workspace_top:
        raise ValueError("candidate workspace and private agent logs must be separate")
    name = str(cfg.exp_name)
    if args.agent == "mlevolve":
        name = f"{args.stamp}_{name}"
    workspace = workspace_top / name
    logs = log_top / name
    if workspace.exists() or logs.exists():
        raise FileExistsError("campaign workspace or logs already exist")
    workspace_top.mkdir(parents=True, exist_ok=True)
    os.chown(workspace_top, 0, 1002)
    workspace_top.chmod(0o2750)
    workspace.mkdir(parents=True)
    os.chown(workspace, 0, 1002)
    workspace.chmod(0o2770)
    if args.agent == "mlmaster":
        working = workspace / "working"
        working.mkdir()
        os.chown(working, 0, 1002)
        working.chmod(0o2770)
    logs.mkdir(parents=True)
    logs.chmod(0o700)


def _write_relay_token(path: Path) -> str:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if path.parent.stat().st_mode & 0o077:
        raise PermissionError("relay token directory is accessible outside its owner")
    value = secrets.token_hex(32)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w", encoding="ascii") as stream:
        stream.write(value + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    return value


def _relay(args: argparse.Namespace) -> None:
    provider_key = os.environ.get("DEEPSEEK_API_KEY", "")
    if not provider_key:
        raise RuntimeError("DeepSeek provider key is absent from relay sidecar")
    from localml_scheduler.execution.deepseek_relay import create_server

    token = _write_relay_token(args.token_file)
    server = create_server("127.0.0.1", args.port, token, provider_key)
    server.serve_forever(poll_interval=0.5)


def _agent(args: argparse.Namespace) -> None:
    if os.geteuid() != 0 or os.getegid() != 1002:
        raise RuntimeError("agent must be root with the candidate workspace group")
    token = _require_token_file(args.token_file)
    source = args.source.resolve(strict=True)
    entry = source / AGENT_ENTRY[args.agent]
    if not entry.is_file():
        raise FileNotFoundError(entry)
    environment = dict(os.environ)
    environment["DEEPSEEK_API_KEY"] = token
    environment["LIGHTNING_V511_CAMPAIGN_ID"] = _require_campaign(args.campaign)
    environment["LIGHTNING_V511_HARDWARE"] = args.hardware
    environment["LIGHTNING_V511_PARALLEL_CAP"] = "3"
    environment["LIGHTNING_CANDIDATE_PYTHON_EXECUTABLE"] = sys.executable
    if args.method == "v511":
        environment["LIGHTNING_SCHEDULER_DECISION_MODE"] = "adaptive_fifo_v511"
        environment["LIGHTNING_SCHEDULER_PACKING_BACKEND"] = "cuda_process"
        environment["LIGHTNING_DIRECT_FIRST_THREE"] = "0"
        environment["LIGHTNING_PLUGINS"] = "scheduler"
    else:
        from omegaconf import OmegaConf

        cfg = OmegaConf.merge(
            OmegaConf.load(args.config), OmegaConf.from_dotlist(args.config_overrides)
        )
        name = f"{args.stamp}_{cfg.exp_name}" if args.agent == "mlevolve" else str(cfg.exp_name)
        events_path = Path(str(cfg.log_dir)) / name / "events.jsonl"
        if not events_path.parent.is_dir() or events_path.exists():
            raise ValueError("baseline event log parent is missing or reused")
        environment["LIGHTNING_PLUGINS"] = ""
        environment["LIGHTNING_HOST_CANDIDATE_ISOLATION"] = "1"
        environment["LIGHTNING_HOST_CANDIDATE_USER"] = "1002"
        environment["HOME"] = "/work/cache"
        environment["MLEVOLVE_BASELINE_EVENTS_FILE" if args.agent == "mlevolve" else
                    "MLMASTER_BASELINE_EVENTS_FILE"] = str(events_path)
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(source), str(source / AGENT_ROOT[args.agent]), environment.get("PYTHONPATH", "")]
    )
    environment["MLEVOLVE_CONFIG_FILE" if args.agent == "mlevolve" else "MLMASTER_CONFIG_FILE"] = str(args.config)
    if args.agent == "mlevolve":
        environment["LIGHTNING_V511_RUN_STAMP"] = args.stamp
    os.chdir(source / AGENT_ROOT[args.agent])
    os.execvpe(sys.executable, [sys.executable, "-u", str(entry), *args.config_overrides], environment)


def _worker(args: argparse.Namespace) -> None:
    from localml_scheduler.config import SchedulerConfig
    from localml_scheduler.client import SchedulerClient
    from localml_scheduler.execution.credential_env import without_sensitive_environment

    if os.geteuid() != 0:
        raise RuntimeError("scheduler worker must be root to drop candidate privileges")
    if without_sensitive_environment(os.environ) != dict(os.environ):
        raise RuntimeError("scheduler worker has a credential variable")
    if Path("/var/run/secrets/kubernetes.io/serviceaccount/token").exists():
        raise RuntimeError("scheduler worker has a Kubernetes service account token")
    if not args.config.is_file() or not args.source.is_dir():
        raise FileNotFoundError("pinned agent source or configuration is missing")
    _require_campaign(args.campaign)
    if args.agent == "mlevolve" and not re.fullmatch(r"[0-9]{8}_[0-9]{6}", args.stamp):
        raise ValueError("MLEvolve requires a fixed run stamp")
    if args.runtime_root.resolve() != _expected_runtime_root(args):
        raise ValueError("scheduler runtime root differs from agent configuration")
    if args.runtime_root.exists() and any(args.runtime_root.iterdir()):
        raise FileExistsError("scheduler runtime root is not fresh")

    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("campaign requires exactly one visible NVIDIA GPU")
    gpu_name = torch.cuda.get_device_name(0)
    gpu_memory = torch.cuda.get_device_properties(0).total_memory
    if args.hardware == "a100":
        valid_gpu = "A100" in gpu_name.upper() and "MIG" not in gpu_name.upper()
        minimum_memory = 39_000 * 1024**2
    else:
        valid_gpu = re.fullmatch(r"(?:NVIDIA )?A10", gpu_name.strip(), flags=re.I) is not None
        minimum_memory = 21 * 1024**3
    if not valid_gpu or gpu_memory < minimum_memory:
        raise RuntimeError(f"campaign requires one full {args.hardware.upper()} GPU")
    os.umask(0o077)
    _prepare_run_layout(args)
    service = None
    if args.method == "v511":
        settings = SchedulerConfig(runtime_root=args.runtime_root)
        settings.gpu_scheduler.device_index = 0
        settings.gpu_scheduler.scheduler_decision_mode = "adaptive_fifo_v511"
        settings.gpu_scheduler.v511_campaign_id = args.campaign
        settings.gpu_scheduler.parallel_job_cap = 3
        settings.gpu_scheduler.packing_backend = "cuda_process"
        settings.gpu_scheduler.__post_init__()
        os.environ["LIGHTNING_V511_SECRETLESS_GPU_WORKER"] = "1"
        client = SchedulerClient(settings)
        service = client.create_service().start(background=True)
    try:
        if service is not None:
            for _ in range(100):
                if client.scheduler_service_active():
                    break
                time.sleep(0.1)
            else:
                raise RuntimeError("scheduler service did not become ready")
        for _ in range(300):
            if args.token_file.is_file():
                try:
                    with urlopen(f"http://127.0.0.1:{args.port}/health", timeout=1) as response:
                        if response.status == 200:
                            break
                except (OSError, URLError):
                    pass
            time.sleep(0.2)
        else:
            raise RuntimeError("DeepSeek relay did not become ready")
        environment = dict(os.environ)
        environment["LIGHTNING_V511_SECRETLESS_GPU_WORKER"] = "1"
        command = [
            sys.executable, "-m", "localml_scheduler.deployments.nautilus_petfinder_v511_entry",
            "agent", "--agent", args.agent, "--source", str(args.source),
            "--config", str(args.config), "--runtime-root", str(args.runtime_root),
            "--campaign", args.campaign, "--stamp", args.stamp,
            "--hardware", args.hardware,
            "--method", args.method,
            "--token-file", str(args.token_file), "--port", str(args.port),
        ]
        for override in args.config_overrides:
            command.extend(["--config-override", override])
        process = subprocess.Popen(command, env=environment, group=1002,
                                   extra_groups=[], umask=0o002,
                                   cwd=str(args.source / AGENT_ROOT[args.agent]))
        code = process.wait()
        print(json.dumps({"event": "agent_exit", "campaign": args.campaign,
                          "returncode": code, "gpu_name": gpu_name,
                          "gpu_memory_bytes": gpu_memory,
                          "hardware": args.hardware,
                          "method": args.method}), flush=True)
        if code:
            raise SystemExit(code)
    finally:
        if service is not None:
            service.stop()


def main() -> None:
    parser = argparse.ArgumentParser()
    modes = parser.add_subparsers(dest="mode", required=True)
    relay = modes.add_parser("relay")
    relay.add_argument("--token-file", type=Path, required=True)
    relay.add_argument("--port", type=int, choices=(8001, 8002), required=True)
    for mode in ("worker", "agent"):
        command = modes.add_parser(mode)
        command.add_argument("--agent", choices=tuple(AGENT_ENTRY), required=True)
        command.add_argument("--source", type=Path, required=True)
        command.add_argument("--config", type=Path, required=True)
        command.add_argument("--runtime-root", type=Path, required=True)
        command.add_argument("--campaign", required=True)
        command.add_argument("--stamp", default="")
        command.add_argument("--hardware", choices=("a100", "a10"), default="a100")
        command.add_argument("--method", choices=("v511", "baseline"), default="v511")
        command.add_argument("--token-file", type=Path, required=True)
        command.add_argument("--port", type=int, choices=(8001, 8002), required=True)
        command.add_argument("--config-override", action="append", default=[], dest="config_overrides")
    args = parser.parse_args()
    {"relay": _relay, "worker": _worker, "agent": _agent}[args.mode](args)


if __name__ == "__main__":
    main()
