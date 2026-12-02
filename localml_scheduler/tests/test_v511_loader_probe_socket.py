"""The controller receives only source-bound probe evidence over the host socket."""

from hashlib import sha256
from pathlib import Path
import tempfile
from threading import Thread
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from localml_scheduler.execution import candidate_runner_service as service

NODE_ID = "a" * 32


def test_private_host_socket_delivers_source_bound_loader_length():
    project = Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory(prefix="p", dir=project / ".cache") as directory:
        root = Path(directory)
        for name in ("source", "data", f"run/{NODE_ID}"):
            (root / name).mkdir(parents=True, mode=0o700)
        source = root / "run" / NODE_ID / "runfile.py"
        source.write_text("print('unused')\n")
        identity = sha256(source.read_bytes()).hexdigest()
        validated = []
        policy = SimpleNamespace(
            project_root=root / "source", dataset_root=root / "data",
            dataset_name="petfinder-pawpularity-score", run_root=root / "run",
            image="pinned@sha256:" + "a" * 64, docker_executable="docker",
            enable_v511_training_receipts=True,
            docker_command=lambda node_id, script: validated.append((node_id, script)),
        )
        address = root / "runner.sock"
        evidence = {"schema": "v511_cpu_loader_length_v1",
                    "source_sha256": identity, "steps_per_epoch": 3}
        with patch("localml_scheduler.adapters.v511_loader_probe.probe_loader_length",
                   return_value=evidence) as mocked:
            with service.create_candidate_server(address, policy, max_timeout_seconds=10) as server:
                thread = Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    actual = service.request_loader_probe(address, f"{NODE_ID}/runfile.py", identity)
                    assert actual == evidence
                    mocked.assert_called_once()
                    assert validated == [(NODE_ID, source)]
                    assert mocked.call_args.kwargs["public_data_root"] == root / "data"
                finally:
                    server.shutdown()
                    thread.join(timeout=3)
                    assert not thread.is_alive()
        with pytest.raises(ValueError, match="invalid source-bound"):
            service.request_loader_probe(address, "../outside.py", identity)
