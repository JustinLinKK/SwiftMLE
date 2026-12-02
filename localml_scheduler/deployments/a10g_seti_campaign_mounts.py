"""Pinned source mounts for the next full-plugin SETI Breakthrough Listen A10G campaign.

This builds a launch argument fragment; it never starts a container.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from localml_scheduler.benchmark_test.campaign_archive_integrity import tree_digest


PROJECT = Path("/mnt/lightning-agent")
FUTURE = PROJECT / ".cache/source_staging/campaign_20261028_seti_future_v1"
IMAGE = "sha256:b41594bf7f7a4c5e6eec896728e2353efaced9d8f831b018294e0dfaff146f51"
DIRECT = {
    "AWS-A10G-1": PROJECT / ".cache/source_staging/campaign_direct_first_three_v4_workspace_view",
    "AWS-A10G-2": PROJECT / ".cache/source_staging/campaign_direct_first_three_v24_a2_cuda_worker_advisory",
}
CHECKER = {"sha256": "648dcba9ccf731369ca57b10561127ed993d8dd82437a8135d852a174d9e7f09",
           "entries": 148, "files": 120}
EXECUTION = {"sha256": "16ba0d6488fa500f8db22e9190b3cf3148f2397f170c730f75536a2cf996147b",
             "entries": 33, "files": 33}
ADAPTER_SHA256 = "91510ae7a4ce88347570b0fbb20b264cc3229e89da4c88397376e62fbd72545b"
AGENT_PACKAGES = {
    "AWS-A10G-1": {
        "Agent/MLEvolve/engine": {"sha256": "0f2d136690540973fdfb6e0eb796c9c51a30bbd37c013f7a8fd3754c8d85e078",
                                  "entries": 24, "files": 22},
        "Agent/MLEvolve/agents": {"sha256": "fd3d8091256af800957d5bd7a85bc26ac92529a8c117646c51f3f57e5281f68e",
                                  "entries": 36, "files": 31},
    },
    "AWS-A10G-2": {
        # ML-Master calls this MLEvolve fixture by path during candidate preflight.
        "Agent/MLEvolve/engine": {"sha256": "0f2d136690540973fdfb6e0eb796c9c51a30bbd37c013f7a8fd3754c8d85e078",
                                  "entries": 24, "files": 22},
        "Agent/ML-Master/agent": {"sha256": "42e7e9ad743fd99342d0201bfd479a645535ea0f42fe23ababc57e081aaaafdd",
                                  "entries": 1, "files": 1},
        "Agent/ML-Master/backend": {"sha256": "b3c7bcc9ecc8790de1a83285f748e2ee9c9c755369e03caf9ae9ce5ff38a4d98",
                                    "entries": 5, "files": 5},
        "Agent/ML-Master/plugins": {"sha256": "626504dfaf0ee5f25f3e2c2b53f6e99d5597d568545e4758ff580df20001a3be",
                                    "entries": 7, "files": 7},
    },
}


def _checked_tree(path: Path, expected: dict[str, object]) -> None:
    if path.is_symlink() or not path.is_dir() or any(child.is_symlink() for child in path.rglob("*")):
        raise RuntimeError(f"unsafe or missing staged package: {path}")
    if tree_digest(path) != expected:
        raise RuntimeError(f"staged package changed: {path}")


def build_source_mounts(host: str) -> list[str]:
    """Verify all runtime sources and return disjoint read-only Docker mounts."""
    if host not in DIRECT:
        raise ValueError("unknown campaign host")
    if FUTURE.is_symlink() or not FUTURE.is_dir() or DIRECT[host].is_symlink():
        raise RuntimeError("source stage is missing or linked")
    sources = {
        "Preflight_checker": FUTURE / "Preflight_checker",
        "localml_scheduler/execution": DIRECT[host] / "localml_scheduler/execution",
        **{relative: FUTURE / "controller_packages" / relative
           for relative in AGENT_PACKAGES[host]},
    }
    for relative, expected in {
        "Preflight_checker": CHECKER,
        "localml_scheduler/execution": EXECUTION,
        **AGENT_PACKAGES[host],
    }.items():
        _checked_tree(sources[relative], expected)
    adapter = DIRECT[host] / "localml_scheduler/adapters/perfseer_candidate.py"
    if (adapter.is_symlink() or not adapter.is_file()
            or hashlib.sha256(adapter.read_bytes()).hexdigest() != ADAPTER_SHA256):
        raise RuntimeError("pinned Predictor adapter changed")
    sources["localml_scheduler/adapters/perfseer_candidate.py"] = adapter
    destinations = [PROJECT / relative for relative in sources]
    if any(a == b or a in b.parents or b in a.parents
           for index, a in enumerate(destinations) for b in destinations[index + 1:]):
        raise RuntimeError("overlapping source mount destinations")
    return [f"type=bind,src={source},dst={PROJECT / relative},readonly"
            for relative, source in sources.items()]


def build_controller_import_smoke(host: str) -> list[str]:
    """Import the complete pinned agent integration in a GPU-free container."""
    mounts = build_source_mounts(host)
    agent = "Agent/MLEvolve" if host == "AWS-A10G-1" else "Agent/ML-Master"
    modules = (
        {"engine.agent_search": "Agent/MLEvolve/engine/agent_search.py",
         "engine.executor": "Agent/MLEvolve/engine/executor.py",
         "engine.staged_seti": "Agent/MLEvolve/engine/staged_seti.py",
         "agents.code_review_agent": "Agent/MLEvolve/agents/code_review_agent.py",
         "agents.result_parse_agent": "Agent/MLEvolve/agents/result_parse_agent.py"}
        if host == "AWS-A10G-1" else
        {"agent.mcts_agent": "Agent/ML-Master/agent/mcts_agent.py",
         "backend.backend_utils": "Agent/ML-Master/backend/backend_utils.py",
         "plugins.manager": "Agent/ML-Master/plugins/manager.py",
         "plugins.preflight": "Agent/ML-Master/plugins/preflight.py",
         "plugins.scheduler": "Agent/ML-Master/plugins/scheduler.py"}
    )
    modules.update({
        "Preflight_checker.plugin": "Preflight_checker/plugin.py",
        "localml_scheduler.execution.candidate_container":
            "localml_scheduler/execution/candidate_container.py",
        "localml_scheduler.adapters.perfseer_candidate":
            "localml_scheduler/adapters/perfseer_candidate.py",
    })
    script = (
        "import importlib\nfrom pathlib import Path\n"
        f"root = Path({str(PROJECT)!r})\nexpected = {modules!r}\n"
        "if not (root / 'Agent/MLEvolve/engine/staged_seti.py').is_file():\n"
        "    raise RuntimeError('missing SETI fixture builder')\n"
        "for module, relative in expected.items():\n"
        "    imported = importlib.import_module(module)\n"
        "    if Path(imported.__file__).resolve() != root / relative:\n"
        "        raise RuntimeError('wrong imported source: ' + module)\n"
        "print('SETI_CONTROLLER_IMPORT_OK')\n"
    )
    args = [
        "docker", "run", "--rm", "--label", "owner=yufanwang",
        "--network", "none", "--read-only", "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges", "--user", "1000:1000",
        "--tmpfs", "/tmp:rw,nosuid,nodev,size=256m,uid=1000,gid=1000",
        "--workdir", str(PROJECT / agent),
        "--mount", f"type=bind,src={PROJECT},dst={PROJECT},readonly",
    ]
    for mount in mounts:
        args.extend(("--mount", mount))
    args.extend((
        "--env", f"PYTHONPATH={PROJECT / agent}:{PROJECT}",
        "--env", "CUDA_VISIBLE_DEVICES=-1",
        "--env", "NVIDIA_VISIBLE_DEVICES=void",
        "--env", "PYTHONDONTWRITEBYTECODE=1",
        "--entrypoint", str(PROJECT / ".venv/bin/python"), IMAGE, "-c", script,
    ))
    return args
