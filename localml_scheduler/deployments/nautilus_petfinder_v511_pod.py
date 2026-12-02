"""Render a credential-free, single-GPU Nautilus Petfinder campaign Pod."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re


IMAGE = (
    "docker.io/downeyflyfan/downeyflyfan-default-docker@"
    "sha256:09a2b51fb763db399477b86a45d63988ac2dad3d3dfa85f2140fdf35fece2245"
)
PVC_ROOT = "downeyflyfan/.cache/petfinder_v511_replay_20261106"
PUBLIC_DATA = "downeyflyfan/mle-bench-data/petfinder-pawpularity-score/prepared/public"
ENTRY_MODULE = "localml_scheduler.deployments.nautilus_petfinder_v511_entry"
AGENTS = {
    "mlevolve": {
        "config": "Agent/MLEvolve/config/MLEvolve_config.yaml",
        "format_entry": "Agent/MLEvolve/engine/validation/format_server.py",
        "format_port": 5005,
        "relay_port": 8001,
    },
    "mlmaster": {
        "config": "Agent/ML-Master/utils/ML-Master_config.yaml",
        "format_entry": "Agent/ML-Master/grading_server.py",
        "format_port": 5001,
        "relay_port": 8002,
    },
}
HARDWARE = {
    "a100": {
        "products": ["NVIDIA-A100-PCIE-40GB", "NVIDIA-A100-SXM4-80GB",
                     "NVIDIA-A100-80GB-PCIe"],
        "resource": "nvidia.com/a100",
    },
    "a10": {"products": ["NVIDIA-A10"], "resource": "nvidia.com/gpu"},
}


def _pvc_mount(name: str, sub_path: str, mount_path: str, *, read_only: bool = True) -> dict:
    return {"name": "yuw-home", "subPath": sub_path, "mountPath": mount_path,
            "readOnly": read_only}


def render_pod(*, agent: str, campaign: str, stamp: str,
               source_version: str = "v6", secret_name: str,
               hardware: str = "a100", method: str = "v511") -> dict:
    """Require distinct run roots and emit no key value or scoped token."""
    if agent not in AGENTS:
        raise ValueError("unsupported agent")
    if hardware not in HARDWARE:
        raise ValueError("unsupported single-GPU hardware")
    if method not in {"v511", "baseline"}:
        raise ValueError("unsupported campaign method")
    if not re.fullmatch(r"[a-z0-9]([-a-z0-9]*[a-z0-9])?", campaign) or len(campaign) > 63:
        raise ValueError("campaign must be a Kubernetes-safe Pod name")
    if not re.fullmatch(r"[0-9]{8}_[0-9]{6}", stamp):
        raise ValueError("fixed run stamp is required")
    if not re.fullmatch(r"v[0-9]+", source_version):
        raise ValueError("source version must be explicit")
    if not re.fullmatch(r"[a-z0-9]([-a-z0-9]*[a-z0-9])?", secret_name):
        raise ValueError("invalid owner-labeled Secret name")
    spec = AGENTS[agent]
    selected_hardware = HARDWARE[hardware]
    run_name = campaign.replace("-", "_")
    full_name = f"{stamp}_{run_name}" if agent == "mlevolve" else run_name
    runtime = (
        f"/work/study/workspaces/{full_name}/scheduler_runtime"
        if agent == "mlevolve" else
        f"/work/study/workspaces/{full_name}/working/scheduler_runtime"
    )
    config = f"/opt/petfinder-source/{spec['config']}"
    source_subpath = f"{PVC_ROOT}/campaign_source_{source_version}"
    venv_subpath = f"{PVC_ROOT}/venvs/{agent}/.venv"
    common_env = [
        {"name": "PYTHONDONTWRITEBYTECODE", "value": "1"},
        {"name": "HF_HOME", "value": "/work/cache/hf"},
        {"name": "XDG_CACHE_HOME", "value": "/work/cache/xdg"},
        {"name": "PYTHONPATH", "value": "/opt/petfinder-source"},
    ]
    common_mounts = [
        _pvc_mount("source", source_subpath, "/opt/petfinder-source"),
        _pvc_mount("venv", venv_subpath, "/opt/petfinder-venv"),
        _pvc_mount("public", PUBLIC_DATA,
                   "/work/datasets/petfinder-pawpularity-score/prepared/public"),
        _pvc_mount("cache", f"{PVC_ROOT}/cache/{campaign}", "/work/cache", read_only=False),
    ]
    overrides = [
        "log_dir=/work/study/logs",
        "workspace_dir=/work/study/workspaces",
        f"exp_name={run_name}",
    ]
    worker_command = [
        "/opt/petfinder-venv/bin/python", "-m", ENTRY_MODULE, "worker",
        "--agent", agent, "--source", "/opt/petfinder-source",
        "--config", config, "--runtime-root", runtime,
        "--campaign", campaign, "--stamp", stamp,
        "--hardware", hardware,
        "--method", method,
        "--token-file", "/relay/private/token", "--port", str(spec["relay_port"]),
    ]
    for override in overrides:
        worker_command.extend(["--config-override", override])
    format_env = [
        *[item for item in common_env if item["name"] != "PYTHONPATH"],
        {"name": "PYTHONPATH", "value": ":".join([
            "/opt/petfinder-source",
            f"/opt/petfinder-source/Agent/{'MLEvolve' if agent == 'mlevolve' else 'ML-Master'}",
            "/opt/mlebench-vendor",
        ])},
        {"name": "DEEPSEEK_API_KEY", "value": "format-server-fixture-only"},
    ]
    if agent == "mlevolve":
        format_env.extend([
            {"name": "MLEVOLVE_CONFIG_FILE", "value": config},
            {"name": "LIGHTNING_V511_CAMPAIGN_ID", "value": campaign},
            {"name": "LIGHTNING_V511_RUN_STAMP", "value": stamp},
            {"name": "GRADING_SERVER_PORT", "value": str(spec["format_port"])},
        ])
    else:
        format_env.append({"name": "MLMASTER_CONFIG_FILE", "value": config})
    return {
        "apiVersion": "v1", "kind": "Pod",
        "metadata": {"name": campaign, "namespace": "ecepxie",
                     "labels": {"owner": "yufanwang", "app": "petfinder-v511-campaign",
                                "agent": agent, "hardware": hardware,
                                "method": method}},
        "spec": {
            "automountServiceAccountToken": False,
            "restartPolicy": "Never",
            "priorityClassName": "opportunistic2",
            "affinity": {"nodeAffinity": {
                "requiredDuringSchedulingIgnoredDuringExecution": {
                    "nodeSelectorTerms": [{"matchExpressions": [{
                        "key": "nvidia.com/gpu.product", "operator": "In",
                        "values": selected_hardware["products"],
                    }]}],
                },
            }},
            "volumes": [
                {"name": "yuw-home", "persistentVolumeClaim": {"claimName": "yuw-home"}},
                {"name": "relay-token", "emptyDir": {}},
            ],
            "containers": [
                {
                    "name": "worker", "image": IMAGE, "imagePullPolicy": "IfNotPresent",
                    "command": worker_command,
                    "env": common_env,
                    "securityContext": {"runAsUser": 0, "runAsGroup": 0,
                                        "allowPrivilegeEscalation": False},
                    "resources": {
                        "requests": {"cpu": "6", "memory": "16Gi",
                                     selected_hardware["resource"]: "1"},
                        "limits": {"cpu": "6", "memory": "27Gi",
                                   selected_hardware["resource"]: "1"},
                    },
                    "volumeMounts": [
                        *common_mounts,
                        _pvc_mount("study", f"{PVC_ROOT}/runs/{campaign}",
                                   "/work/study", read_only=False),
                        {"name": "relay-token", "mountPath": "/relay"},
                        _pvc_mount("model", f"{PVC_ROOT}/models/bge-base-en-v1.5",
                                   "/work/models/bge-base-en-v1.5"),
                    ],
                },
                {
                    "name": "relay", "image": IMAGE, "imagePullPolicy": "IfNotPresent",
                    "command": ["/opt/petfinder-venv/bin/python", "-m", ENTRY_MODULE,
                                "relay", "--token-file", "/relay/private/token",
                                "--port", str(spec["relay_port"])],
                    "env": [*common_env, {"name": "DEEPSEEK_API_KEY",
                           "valueFrom": {"secretKeyRef": {"name": secret_name,
                                                          "key": "DEEPSEEK_API_KEY"}}}],
                    "securityContext": {"runAsUser": 0, "runAsGroup": 0,
                                        "allowPrivilegeEscalation": False},
                    "resources": {"requests": {"cpu": "1", "memory": "512Mi"},
                                  "limits": {"cpu": "1", "memory": "1Gi"}},
                    "volumeMounts": [common_mounts[0], common_mounts[1],
                                     {"name": "relay-token", "mountPath": "/relay"}],
                },
                {
                    "name": "format", "image": IMAGE, "imagePullPolicy": "IfNotPresent",
                    "command": ["/opt/petfinder-venv/bin/python", "-u",
                                f"/opt/petfinder-source/{spec['format_entry']}", *overrides],
                    "env": format_env,
                    "securityContext": {"runAsUser": 0, "runAsGroup": 0,
                                        "allowPrivilegeEscalation": False},
                    "resources": {"requests": {"cpu": "1", "memory": "512Mi"},
                                  "limits": {"cpu": "1", "memory": "1Gi"}},
                    "volumeMounts": [
                        *common_mounts[:3],
                        _pvc_mount("vendor", f"{PVC_ROOT}/mlebench_vendor_507f92e",
                                   "/opt/mlebench-vendor"),
                        _pvc_mount("study", f"{PVC_ROOT}/runs/{campaign}",
                                   "/work/study", read_only=False),
                    ],
                    "workingDir": "/work/study",
                },
            ],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", choices=tuple(AGENTS), required=True)
    parser.add_argument("--campaign", required=True)
    parser.add_argument("--stamp", required=True)
    parser.add_argument("--secret-name", required=True)
    parser.add_argument("--source-version", default="v6")
    parser.add_argument("--hardware", choices=tuple(HARDWARE), default="a100")
    parser.add_argument("--method", choices=("v511", "baseline"), default="v511")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pod = render_pod(agent=args.agent, campaign=args.campaign, stamp=args.stamp,
                     source_version=args.source_version, secret_name=args.secret_name,
                     hardware=args.hardware, method=args.method)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(pod, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
