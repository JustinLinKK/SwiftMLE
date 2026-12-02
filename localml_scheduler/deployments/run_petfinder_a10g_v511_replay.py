"""A10G fixed-code Petfinder replay with calibration, baseline, and v5.1.1 arms.

This is a scheduler-only replay of archived DeepSeek-generated programs, not a
new agent search. A serial pass measures per-program device peaks. The baseline
arm may place three calibrated programs. The production v5.1.1 arm has no
source-bound reservations and must apply its actual opaque-code admission gate.
The separate ``v511_calibrated`` arm uses source-bound whole-program peaks from
the serial pass; it is empirical calibration, not the released A10G student.
No language-model API or agent process is called.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from subprocess import DEVNULL, Popen, TimeoutExpired, run
from typing import Any
import argparse
import json
import math
import os
import shutil
import signal
import time


MAX_CANDIDATE_SECONDS = 600
POLL_SECONDS = 0.5
MIN_RESERVATION_MIB = 2048


def _sha(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, payload: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def _event(path: Path, payload: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _gpu() -> dict[str, Any]:
    result = run(
        ["nvidia-smi", "--query-gpu=name,uuid,memory.used,memory.total",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=5, check=True,
    )
    rows = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if len(rows) != 1:
        raise RuntimeError("exactly one assigned A10G GPU must be visible")
    parts = [value.strip() for value in rows[0].split(",")]
    if len(parts) != 4 or "A10G" not in parts[0] or "MIG" in parts[0].upper():
        raise RuntimeError("assigned GPU is not a full A10G")
    used, total = (int(value) for value in parts[2:])
    if total < 21_000 or not 0 <= used <= total:
        raise RuntimeError("full A10G memory identity is missing or invalid")
    return {"name": parts[0], "uuid": parts[1], "used_mib": used, "total_mib": total}


def _host_memory() -> dict[str, int]:
    for current_name, limit_name in (
        ("/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory.max"),
        ("/sys/fs/cgroup/memory/memory.usage_in_bytes",
         "/sys/fs/cgroup/memory/memory.limit_in_bytes"),
    ):
        current, limit = Path(current_name), Path(limit_name)
        if current.is_file() and limit.is_file():
            used_raw, limit_raw = current.read_text().strip(), limit.read_text().strip()
            if limit_raw == "max":
                raise RuntimeError("candidate Pod requires an explicit memory cgroup limit")
            used, total = int(used_raw) // (1024 * 1024), int(limit_raw) // (1024 * 1024)
            if total < 12 * 1024 or used > total:
                raise RuntimeError("candidate Pod has insufficient bounded host memory")
            return {"used_mib": used, "total_mib": total}
    raise RuntimeError("candidate Pod memory cgroup could not be read")


def _load_manifest(path: Path, agent: str) -> list[dict[str, Any]]:
    manifest = json.loads(path.read_text())
    if manifest.get("schema") != "petfinder_fixed_generated_replay_v1":
        raise ValueError("wrong fixed-code replay manifest")
    rows = manifest["agents"][agent]
    if (len(rows) != 50 or [row["step"] for row in rows] != list(range(1, 51))
            or len({row["node_id"] for row in rows}) != 50):
        raise ValueError("expected exactly 50 ordered distinct executed programs")
    for row in rows:
        source = (path.parent / row["source"]).resolve(strict=True)
        source.relative_to(path.parent.resolve(strict=True))
        if _sha(source) != row["sha256"]:
            raise ValueError("candidate source digest changed")
        row["absolute_source"] = str(source)
    return rows


def _child_environment(work: Path, shared_cache: Path) -> dict[str, str]:
    # Explicit allowlist: neither DeepSeek credentials nor agent state enter a
    # generated candidate. All writable caches stay in the run's .cache tree.
    allowed = {"PATH", "LANG", "LC_ALL", "LD_LIBRARY_PATH", "CONDA_PREFIX",
               "VIRTUAL_ENV", "CUDA_HOME", "CUDA_PATH", "NVIDIA_VISIBLE_DEVICES",
               "NVIDIA_DRIVER_CAPABILITIES", "PYTHONNOUSERSITE"}
    env = {key: value for key, value in os.environ.items() if key in allowed}
    env.update({
        "HOME": str(work / ".cache"),
        "XDG_CACHE_HOME": str(work / ".cache"),
        "HF_HOME": str(shared_cache / "huggingface"),
        "TORCH_HOME": str(shared_cache / "torch"),
        "HF_HUB_OFFLINE": "0",
        "TRANSFORMERS_OFFLINE": "0",
        "CUDA_VISIBLE_DEVICES": "0",
        "PYTHONUNBUFFERED": "1",
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "2",
        "TOKENIZERS_PARALLELISM": "false",
        "PYTHONPATH": str(shared_cache / "petfinder_v511_replay_20261106" / "pythonpkgs"),
    })
    return env


def _dependency_gate(python: str, shared_cache: Path, work: Path) -> None:
    result = run(
        [python, "-c", "import torch, torchvision, timm, cv2, pandas, sklearn, lightgbm, transformers; "
         "assert torch.cuda.is_available(); assert 'A10G' in torch.cuda.get_device_name(0)"],
        cwd=work, env=_child_environment(work, shared_cache),
        capture_output=True, text=True, timeout=60,
    )
    if result.returncode:
        # Dependency stderr can contain environment details; keep it out of
        # controller logs and report the failing import only by exit status.
        raise RuntimeError(f"candidate dependency/CUDA gate failed ({result.returncode})")


@dataclass
class Active:
    row: dict[str, Any]
    process: Popen
    started: float
    work: Path
    stdout: Any
    stderr: Any
    peak_gpu_mib: int = 0
    peak_host_mib: int = 0
    timed_out: bool = False


def _terminate(group: Active) -> None:
    try:
        os.killpg(group.process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        group.process.wait(timeout=3)
    except TimeoutExpired:
        try:
            os.killpg(group.process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        group.process.wait(timeout=5)


def _prepare_work(output: Path, row: dict[str, Any], public_data: Path) -> Path:
    work = output / "nodes" / f"{row['step']:02d}_{row['node_id']}"
    work.mkdir(parents=True, exist_ok=False)
    (work / "input").symlink_to(public_data, target_is_directory=True)
    (work / "working").mkdir()
    (work / "submission").mkdir()
    (work / ".cache").mkdir()
    return work


def _launch(row: dict[str, Any], output: Path, public_data: Path,
            shared_cache: Path, python: str, events: Path) -> Active:
    source = Path(row["absolute_source"])
    if _sha(source) != row["sha256"]:
        raise ValueError("source changed before launch")
    work = _prepare_work(output, row, public_data)
    stdout = (work / "stdout.log").open("w", encoding="utf-8")
    stderr = (work / "stderr.log").open("w", encoding="utf-8")
    try:
        process = Popen([python, str(source)], cwd=work, stdin=DEVNULL,
                        stdout=stdout, stderr=stderr,
                        env=_child_environment(work, shared_cache),
                        start_new_session=True)
    except BaseException:
        stdout.close(); stderr.close()
        raise
    started = time.monotonic()
    active = Active(row, process, started, work, stdout, stderr)
    try:
        _event(events, {"kind": "candidate_started", "node_id": row["node_id"],
                        "step": row["step"], "source_sha256": row["sha256"],
                        "pid": process.pid, "monotonic": started, "wall_unix": time.time()})
    except BaseException:
        _terminate(active)
        stdout.close(); stderr.close()
        raise
    return active


def _jobs(rows: list[dict[str, Any]], accepted: float, agent: str):
    from localml_scheduler.adapters.mlevolve import build_mlevolve_job
    jobs = {}
    for row in rows:
        job = build_mlevolve_job(
            workflow_id=f"petfinder-a10g-{agent}-fixed-replay",
            baseline_model_id=f"{agent}:{row['node_id']}",
            baseline_model_path=row["absolute_source"],
            runner_target="localml_scheduler.adapters.mlevolve_runner:run_mlevolve_script_job",
            task_type=f"{agent}_candidate", packing_eligible=True,
            metadata={"node_id": row["node_id"], "v51_accepted_at": accepted},
        )
        job.job_id = row["node_id"]
        job.queue_sequence = row["step"]
        jobs[row["node_id"]] = job
    return jobs


def _reservations(path: Path, rows: list[dict[str, Any]], gpu_uuid: str) -> tuple[dict[str, int], dict[str, int]]:
    baseline = json.loads(path.read_text())
    current = _gpu()
    prior_gpu = baseline.get("gpu") or {}
    if (baseline.get("schema") != "petfinder_fixed_replay_result_v1"
            or baseline.get("arm") != "serial"
            or current["uuid"] != gpu_uuid
            or prior_gpu.get("name") != current["name"]
            or prior_gpu.get("total_mib") != current["total_mib"]):
        raise ValueError("serial calibration must use the same full A10G product and memory size")
    by_id = {row["node_id"]: row for row in baseline["candidates"]}
    if set(by_id) != {row["node_id"] for row in rows}:
        raise ValueError("serial calibration lacks the exact source cohort")
    gpu_result, host_result = {}, {}
    for row in rows:
        prior = by_id[row["node_id"]]
        if (prior["source_sha256"] != row["sha256"]
                or prior["peak_gpu_mib"] < 0 or prior["peak_host_mib"] < 0):
            raise ValueError("serial calibration source or peak mismatch")
        gpu_result[row["node_id"]] = max(
            MIN_RESERVATION_MIB,
            math.ceil(prior["peak_gpu_mib"] * 1.2) + 1024,
        )
        host_result[row["node_id"]] = max(
            MIN_RESERVATION_MIB,
            math.ceil(prior["peak_host_mib"] * 1.2) + 1024,
        )
    return gpu_result, host_result


def replay(*, manifest: Path, agent: str, arm: str, public_data: Path,
           shared_cache: Path, output: Path, python: str, serial_result: Path | None) -> None:
    if output.exists():
        raise FileExistsError("refusing to overwrite an existing replay run")
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = _load_manifest(manifest, agent)
    if not (public_data / "train.csv").is_file() or not (public_data / "train").is_dir():
        raise FileNotFoundError("public Petfinder data is missing")
    if not (shared_cache / "torch").is_dir() or not (shared_cache / "huggingface").is_dir():
        raise FileNotFoundError("shared model caches are missing")
    gpu = _gpu()
    if gpu["used_mib"] > 512:
        raise RuntimeError("replay requires an otherwise idle assigned A10G")
    host = _host_memory()
    if host["used_mib"] > host["total_mib"] * .3:
        raise RuntimeError("candidate Pod must start with ample free host memory")
    if shutil.disk_usage(output.parent).free < 60 * 1024**3:
        raise RuntimeError("candidate output volume needs at least 60 GiB free")
    _dependency_gate(python, shared_cache, output.parent)
    if _gpu()["used_mib"] > 512:
        raise RuntimeError("GPU did not return to idle after dependency smoke")
    v511_arm = arm in {"v511", "v511_calibrated"}
    reservations, host_reservations = (
        _reservations(serial_result, rows, gpu["uuid"])
        if arm in {"baseline", "v511", "v511_calibrated"} and serial_result is not None
        else ({}, {})
    )
    if arm in {"baseline", "v511", "v511_calibrated"} and len(reservations) != 50:
        raise ValueError("placement arms require all 50 source-bound solo reservations")
    output.mkdir(parents=True)
    events = output / "events.jsonl"
    controller = None
    if v511_arm:
        from localml_scheduler.scheduler.adaptive_fifo_v511 import AdaptiveFIFO511Controller
        from localml_scheduler.scheduler.fifo_experience import ExperienceStore
        controller = AdaptiveFIFO511Controller(
            "individual", store=ExperienceStore(output.name, path=output / "history" / output.name),
            episode=output.name, gpu_name=gpu["name"])
    accepted = time.monotonic()
    jobs = _jobs(rows, accepted, agent) if controller else {}
    pending = list(rows)
    active: dict[str, Active] = {}
    done: dict[str, float] = {}
    candidates: list[dict[str, Any]] = []
    budget = math.floor(gpu["total_mib"] * .9)
    host_budget = math.floor(host["total_mib"] * .85)
    if any(value > budget for value in reservations.values()):
        raise RuntimeError("a solo GPU reservation exceeds the safe A10G budget")
    if arm == "baseline":
        # A padded calibration reservation can exceed the packing budget even
        # when the observed solo peak did not. The raw whole-Pod solo peak
        # proves eligibility to run alone; padded values still govern packing.
        prior = {row["node_id"]: row for row in json.loads(serial_result.read_text())["candidates"]}
        if any(prior[node_id]["peak_host_mib"] > host_budget
               for node_id in host_reservations):
            raise RuntimeError("a measured solo host peak exceeds the Pod packing budget")
    trusted_reservations = {}
    if arm == "v511_calibrated":
        from localml_scheduler.scheduler.v511_production_admission import VerifiedReservation
        prior = {row["node_id"]: row for row in json.loads(serial_result.read_text())["candidates"]}
        if any(prior[node_id]["peak_host_mib"] > host_budget for node_id in host_reservations):
            raise RuntimeError("a measured solo host peak exceeds the Pod packing budget")
        # Padded reservations above the packing budget cannot support shared
        # placement. Leave those exact sources on the production opaque-solo
        # fallback rather than clipping a safety margin to force admission.
        idle_host_allowance = max(2048, host["used_mib"] + 1024)
        trusted_reservations = {
            row["node_id"]: VerifiedReservation(
                row["sha256"], "a10g", reservations[row["node_id"]],
                host_reservations[row["node_id"]],
            )
            for row in rows
            if host_reservations[row["node_id"]] + idle_host_allowance <= host_budget
        }
        if not trusted_reservations:
            raise RuntimeError("no source-bound whole-program calibrations can be admitted")
    run_started = time.monotonic()
    last_progress = run_started
    try:
        while pending or active:
            if (arm == "v511_calibrated" and pending and not active
                    and time.monotonic() - last_progress > 600):
                raise RuntimeError("calibrated FIFO head made no admission progress for 600 seconds")
            sample = _gpu()
            host_sample = _host_memory()
            if sample["uuid"] != gpu["uuid"]:
                raise RuntimeError("GPU identity changed")
            if (host_sample["total_mib"] != host["total_mib"]
                    or host_sample["used_mib"] > host["total_mib"] * .93):
                raise RuntimeError("Pod memory identity changed or approached its hard limit")
            if shutil.disk_usage(output).free < 20 * 1024**3:
                raise RuntimeError("candidate output volume approached its disk reserve")
            for node_id, group in list(active.items()):
                group.peak_gpu_mib = max(group.peak_gpu_mib, sample["used_mib"])
                group.peak_host_mib = max(group.peak_host_mib, host_sample["used_mib"])
                if group.process.poll() is None and time.monotonic() - group.started >= MAX_CANDIDATE_SECONDS:
                    group.timed_out = True
                    _terminate(group)
                code = group.process.poll()
                if code is None:
                    continue
                ended = time.monotonic()
                _terminate(group)
                group.stdout.close(); group.stderr.close()
                result = {"node_id": node_id, "step": group.row["step"],
                          "source_sha256": group.row["sha256"], "exit_code": code,
                          "timed_out": group.timed_out, "started_monotonic": group.started,
                          "ended_monotonic": ended, "elapsed_seconds": ended - group.started,
                          "peak_gpu_mib": group.peak_gpu_mib,
                          "peak_host_mib": group.peak_host_mib,
                          "stdout": str((group.work / "stdout.log").relative_to(output)),
                          "stderr": str((group.work / "stderr.log").relative_to(output))}
                _event(events, {"kind": "candidate_finished", **result, "wall_unix": time.time()})
                candidates.append(result)
                done[node_id] = ended
                del active[node_id]
                last_progress = ended
            if controller:
                controller.observe(now=time.monotonic(),
                                   queued_jobs=[jobs[row["node_id"]] for row in pending],
                                   running_jobs=[jobs[node_id] for node_id in active],
                                   profiles={}, gpu_sample={**sample, "memory_budget_mib": budget},
                                   completed_job_ids=done)
            limit = (1 if arm == "serial" else
                     3 if arm == "baseline" else controller.admission_limit)
            while pending and len(active) < limit:
                head = pending[0]
                node_id = head["node_id"]
                admission = None
                if v511_arm:
                    from localml_scheduler.scheduler.v511_production_admission import (
                        ResourceSnapshot, decide_admission,
                    )
                    current_receipts = trusted_reservations
                    if (arm == "v511_calibrated" and not active
                            and node_id in trusted_reservations
                            and (host_sample["used_mib"] + host_reservations[node_id] > host_budget
                                 or sample["used_mib"] + reservations[node_id] > budget)):
                        # Reclaimable cache can outlive a preceding worker.
                        # Drop this receipt for the current FIFO head and use
                        # the production solo fallback; never clip its peak.
                        current_receipts = {key: value for key, value in trusted_reservations.items()
                                            if key != node_id}
                    admission = decide_admission(
                        queued=[jobs[row["node_id"]] for row in pending],
                        active=[jobs[key] for key in active],
                        snapshot=ResourceSnapshot(
                            sample["used_mib"], sample["total_mib"],
                            host_sample["used_mib"], host_sample["total_mib"],
                            time.monotonic(),
                        ),
                        controller_alpha=controller.admission_limit,
                        max_parallel=3, hardware_key="a10g",
                        packing_backend="cuda_process",
                        backend_available={"exclusive": True, "cuda_process": True},
                        trusted_reservations=current_receipts,
                    )
                    if not admission.allowed:
                        break
                elif arm == "baseline":
                    reserve = reservations[node_id]
                    occupied = sum(reservations[key] for key in active)
                    if active and max(occupied, sample["used_mib"]) + reserve > budget:
                        break
                    host_reserve = host_reservations[node_id]
                    heavy_solo = host_reserve > host_budget
                    if not active:
                        # Reuse the verified solo calibration. Page cache
                        # left by prior jobs is already included in this
                        # whole-Pod sample; adding a padded reservation to it
                        # would double-count and can deadlock the FIFO head.
                        if sample["used_mib"] > 512 or host_sample["used_mib"] > host_budget:
                            break
                    elif heavy_solo:
                        break
                    else:
                        host_occupied = sum(host_reservations[key] for key in active)
                        if max(host_occupied, host_sample["used_mib"]) + host_reserve > host_budget:
                            break
                group = _launch(head, output, public_data, shared_cache, python, events)
                active[node_id] = group
                last_progress = group.started
                if controller:
                    jobs[node_id].metadata["placement_backend"] = admission.backend_name
                    controller.on_launch(node_id, group.started)
                pending.pop(0)
                if v511_arm:
                    _event(events, {"kind": "v511_admission", "node_id": node_id,
                                    "decision": admission.to_dict(),
                                    "monotonic": group.started})
                elif arm == "baseline":
                    _event(events, {"kind": "baseline_admission",
                                    "node_id": node_id,
                                    "alpha": limit,
                                    "resident_count": len(active), "reservation_mib": reservations[node_id],
                                    "sum_reservations_mib": sum(reservations[key] for key in active),
                                    "device_used_mib": sample["used_mib"], "budget_mib": budget,
                                    "host_reservation_mib": host_reservations[node_id],
                                    "host_padded_reservation_forces_solo": heavy_solo,
                                    "host_used_mib": host_sample["used_mib"],
                                    "host_budget_mib": host_budget,
                                    "monotonic": group.started})
            time.sleep(POLL_SECONDS)
    finally:
        for group in active.values():
            _terminate(group)
            group.stdout.close(); group.stderr.close()
        if controller:
            _write_json(output / "v511_policy.json", {
                "source_commit": "14b28fe62745a5e6172e675bffa228a96ec34d06",
                "initial_alpha": controller.initial_hardware_alpha,
                "final_alpha": controller.admission_limit,
                "events": controller.events,
                "profiles_supplied": False,
                "trusted_reservations_supplied": bool(trusted_reservations),
                "trusted_reservation_count": len(trusted_reservations),
                "reservation_origin": (
                    "same-source serial whole-program A10G calibration"
                    if trusted_reservations else None),
                "limitation": (
                    "empirical repeat-workload calibration, not the released A10G student; "
                    "rate adaptation still abstains without verified training progress"
                    if trusted_reservations else
                    "opaque generated code has no verified source-bound reservation; "
                    "production v5.1.1 admits it solo and abstains from rate adaptation"),
            })
            controller.close_episode()
    if len(candidates) != 50 or len({row["node_id"] for row in candidates}) != 50:
        raise RuntimeError("replay did not produce 50 distinct terminal executions")
    _write_json(output / "result.json", {
        "schema": "petfinder_fixed_replay_result_v1", "agent": agent, "arm": arm,
        "gpu": gpu, "manifest_sha256": _sha(manifest),
        "runner_sha256": _sha(Path(__file__)),
        "v511_controller_sha256": (
            _sha(Path(__file__).resolve().parents[1] / "scheduler" / "adaptive_fifo_v511.py")
            if controller else None),
        "host_memory_at_start": host,
        "peak_measurement_scope": "whole-device and whole-Pod samples; serial calibration has one candidate resident at a time",
        "run_started_monotonic": run_started,
        "run_ended_monotonic": time.monotonic(),
        "makespan_seconds": max(row["ended_monotonic"] for row in candidates) - run_started,
        "candidates": sorted(candidates, key=lambda item: item["step"]),
        "scope": "A10G fixed DeepSeek-generated code scheduler replay; no new agent generation",
    })


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--agent", choices=("mlevolve", "mlmaster"), required=True)
    parser.add_argument("--arm", choices=("serial", "baseline", "v511", "v511_calibrated"),
                        required=True)
    parser.add_argument("--public-data", type=Path, required=True)
    parser.add_argument("--shared-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--python", default="python")
    parser.add_argument("--serial-result", type=Path)
    args = parser.parse_args()
    replay(manifest=args.manifest, agent=args.agent, arm=args.arm,
           public_data=args.public_data, shared_cache=args.shared_cache,
           output=args.output, python=args.python, serial_result=args.serial_result)


if __name__ == "__main__":
    main()
