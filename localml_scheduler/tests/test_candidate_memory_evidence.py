"""A candidate memory observation is bounded by host cgroup identity."""

from hashlib import sha256
import json
from pathlib import Path
from threading import Thread
from types import SimpleNamespace

import pytest

from localml_scheduler.execution.candidate_memory_evidence import (
    CandidateMemoryEvidence, CandidateMemorySample, read_cgroup_memory,
    read_gpu_process_memory_mib, read_candidate_memory_receipt,
)
from localml_scheduler.execution import candidate_runner_service as runner
from localml_scheduler.execution.candidate_container import CandidateResult


def test_host_cgroup_limit_and_peak_are_verified_without_candidate_metadata(tmp_path):
    proc = tmp_path / "proc" / "321"
    proc.mkdir(parents=True)
    (proc / "cgroup").write_text("0::/system.slice/docker-abc.scope\n")
    cgroups = tmp_path / "sys" / "system.slice" / "docker-abc.scope"
    cgroups.mkdir(parents=True)
    (cgroups / "memory.peak").write_text("2000000\n")
    (cgroups / "memory.max").write_text("4000000\n")
    assert read_cgroup_memory(321, proc_root=tmp_path / "proc",
                              cgroup_root=tmp_path / "sys") == (
                                  "system.slice/docker-abc.scope", 2_000_000, 4_000_000,
                              )
    (cgroups / "memory.max").write_text("max\n")
    with pytest.raises(ValueError, match="finite"):
        read_cgroup_memory(321, proc_root=tmp_path / "proc",
                           cgroup_root=tmp_path / "sys")


def test_gpu_sample_and_host_owned_receipt_keep_lower_bound_scope(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "localml_scheduler.execution.candidate_memory_evidence.subprocess.run",
        lambda *_args, **_kwargs: SimpleNamespace(
            stdout="42, 512 MiB\n321, 2700 MiB\n", returncode=0,
        ),
    )
    assert read_gpu_process_memory_mib(321) == 2700
    assert read_gpu_process_memory_mib(999) is None
    evidence = CandidateMemoryEvidence(
        node_id="a" * 32, source_sha256="b" * 64,
        image_sha256="sha256:" + "c" * 64,
    )
    evidence.observe(CandidateMemorySample("system.slice/docker-abc.scope",
                                          2_000_000, 4_000_000, 2700))
    evidence.observe(CandidateMemorySample("system.slice/docker-abc.scope",
                                          3_000_000, 4_000_000, None))
    path = tmp_path / "memory.json"
    evidence.write_once(path)
    payload = json.loads(path.read_text())
    assert payload["host_cgroup_peak_bytes_observed"] == 3_000_000
    assert payload["host_cgroup_limit_bytes_enforced"] == 4_000_000
    assert payload["gpu_process_peak_mib_sampled_lower_bound"] == 2700
    assert payload["sample_count"] == 2
    with pytest.raises(ValueError, match="already exists"):
        evidence.write_once(path)
    with pytest.raises(ValueError, match="identity changed"):
        evidence.observe(CandidateMemorySample("other", 1, 4_000_000, 1))
    assert read_candidate_memory_receipt(
        path, node_id="a" * 32, source_sha256="b" * 64,
        image_sha256="sha256:" + "c" * 64,
        operator_envelope_mib=(3000, 4),
    )["gpu_process_peak_mib_sampled_lower_bound"] == 2700
    with pytest.raises(ValueError, match="envelope"):
        read_candidate_memory_receipt(
            path, node_id="a" * 32, source_sha256="b" * 64,
            image_sha256="sha256:" + "c" * 64,
            operator_envelope_mib=(2500, 4),
        )
    with pytest.raises(ValueError, match="identity"):
        read_candidate_memory_receipt(
            path, node_id="a" * 32, source_sha256="d" * 64,
            image_sha256="sha256:" + "c" * 64,
            operator_envelope_mib=(3000, 4),
        )
    with pytest.raises(ValueError, match="identity"):
        read_candidate_memory_receipt(
            path, node_id="a" * 32, source_sha256="b" * 64,
            image_sha256="sha256:" + "d" * 64,
            operator_envelope_mib=(3000, 4),
        )
    with pytest.raises(ValueError, match="envelope"):
        read_candidate_memory_receipt(
            path, node_id="a" * 32, source_sha256="b" * 64,
            image_sha256="sha256:" + "c" * 64,
            operator_envelope_mib=(3000, 3),
        )
    payload["gpu_process_peak_mib_sampled_lower_bound"] = None
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="envelope"):
        read_candidate_memory_receipt(
            path, node_id="a" * 32, source_sha256="b" * 64,
            image_sha256="sha256:" + "c" * 64,
            operator_envelope_mib=(3000, 4),
        )


@pytest.mark.parametrize("change_source", [False, True])
def test_runner_records_only_unchanged_source_without_changing_candidate_result(
    tmp_path, monkeypatch, change_source,
):
    for name in ("control", "project", "dataset", "run"):
        (tmp_path / name).mkdir(mode=0o700)
    node_id = "a" * 32
    workspace = tmp_path / "run" / "node"
    workspace.mkdir(mode=0o700)
    source = workspace / "runfile.py"
    source.write_text("print('candidate')\n")
    image = "sha256:" + "b" * 64
    policy = SimpleNamespace(
        project_root=tmp_path / "project", dataset_root=tmp_path / "dataset",
        run_root=tmp_path / "run", image=image,
        enable_v511_training_receipts=True,
        docker_command=lambda *_args: ["validated"],
    )
    monkeypatch.setattr(runner, "read_cgroup_memory", lambda _pid: ("docker/test", 123, 456))
    monkeypatch.setattr(runner, "read_gpu_process_memory_mib", lambda _pid: 78)

    def fake_run(_policy, _node_id, _script, **kwargs):
        kwargs["on_started"](321)
        if change_source:
            source.write_text("print('changed')\n")
        return CandidateResult(exit_code=1, stdout="", stderr="", timed_out=False,
                               elapsed_seconds=0.01)

    monkeypatch.setattr(runner, "run_candidate", fake_run)
    address = tmp_path / "control" / "runner.sock"
    with runner.create_candidate_server(address, policy, max_timeout_seconds=1) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            result = runner.submit_candidate(address, node_id, "node/runfile.py",
                                             timeout_seconds=1)
            assert result.exit_code == 1
        finally:
            server.shutdown()
            worker.join(timeout=3)
    receipt = tmp_path / "control" / "evidence" / f"{node_id}.json"
    if change_source:
        assert not receipt.exists()
    else:
        payload = json.loads(receipt.read_text())
        assert payload["source_sha256"] == sha256(source.read_bytes()).hexdigest()
        assert payload["image_sha256"] == image
        assert payload["host_cgroup_limit_bytes_enforced"] == 456
        assert payload["host_cgroup_peak_bytes_observed"] == 123
