"""The trusted runner must not starve an older GPU request."""

import json
from pathlib import Path
import socket
import tempfile
from threading import Event, Lock, Thread
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from localml_scheduler.execution import candidate_runner_service as service
from localml_scheduler.execution.candidate_container import CandidateResult


class CandidateRunnerFIFOTest(unittest.TestCase):
    def _run_case(self, *, disconnect_middle: bool,
                  enough_memory_for_three: bool = False) -> list[str]:
        with tempfile.TemporaryDirectory(prefix="smfifo-") as temporary:
            root = Path(temporary)
            for name in ("socket", "project", "data", "run"):
                (root / name).mkdir(mode=0o700)
            policy = SimpleNamespace(
                project_root=root / "project",
                dataset_root=root / "data",
                run_root=root / "run",
            )
            address = root / "socket" / "runner.sock"
            first_started = Event()
            release_first = Event()
            observed: list[str] = []
            lock = Lock()

            def fake_run(_policy, node_id, _script, **_kwargs):
                with lock:
                    observed.append(node_id)
                if node_id == "a" * 32:
                    first_started.set()
                    self.assertTrue(release_first.wait(3))
                return CandidateResult(
                    exit_code=1, stdout="", stderr="", timed_out=False,
                    elapsed_seconds=0.01,
                )

            with patch.object(service, "run_candidate", side_effect=fake_run):
                with service.create_candidate_server(
                    address, policy, max_timeout_seconds=1,
                    max_parallel_run=3,
                    memory_budget_mb=57000 if enough_memory_for_three else 19500,
                    fallback_peak_mb=19000,
                ) as server:
                    worker = Thread(target=server.serve_forever, daemon=True)
                    worker.start()
                    clients = []
                    try:
                        for letter in "abc":
                            client = socket.socket(socket.AF_UNIX)
                            client.settimeout(3)
                            client.connect(str(address))
                            client.sendall(json.dumps({
                                "node_id": letter * 32,
                                "script": "node/runfile.py",
                                "timeout_seconds": 1,
                            }).encode() + b"\n")
                            clients.append(client)
                            if letter == "a":
                                self.assertTrue(first_started.wait(3))
                            else:
                                time.sleep(0.05)
                        if disconnect_middle:
                            clients[1].close()
                        if enough_memory_for_three:
                            deadline = time.monotonic() + 2
                            while len(observed) < 3 and time.monotonic() < deadline:
                                time.sleep(0.01)
                            self.assertEqual(len(observed), 3)
                        release_first.set()
                        for index in (0, 2) if disconnect_middle else (0, 1, 2):
                            response = clients[index].makefile("rb").readline()
                            self.assertEqual(json.loads(response)["exit_code"], 1)
                    finally:
                        release_first.set()
                        for client in clients:
                            client.close()
                        server.shutdown()
                        worker.join(timeout=3)
            return observed

    def test_waiters_enter_in_arrival_order_with_one_gpu_reservation(self) -> None:
        self.assertEqual(self._run_case(disconnect_middle=False), [
            "a" * 32, "b" * 32, "c" * 32,
        ])

    def test_disconnected_waiter_does_not_block_next_candidate(self) -> None:
        self.assertEqual(self._run_case(disconnect_middle=True), [
            "a" * 32, "c" * 32,
        ])

    def test_three_candidates_can_run_when_budget_allows(self) -> None:
        self.assertEqual(self._run_case(
            disconnect_middle=False, enough_memory_for_three=True,
        ), ["a" * 32, "b" * 32, "c" * 32])


if __name__ == "__main__":
    unittest.main()
