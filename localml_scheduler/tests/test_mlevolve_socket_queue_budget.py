"""Regression for serial GPU admission behind pipelined MLEvolve drafts."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import os
import unittest

from engine.executor import Interpreter, _link_candidate_input


class MLEvolveSocketQueueBudgetTest(unittest.TestCase):
    def test_candidate_input_link_survives_run_root_remount(self) -> None:
        with TemporaryDirectory(dir=Path.cwd() / ".cache", prefix="mlevolve_input_") as temp:
            root = Path(temp)
            workspace = root / "workspace"
            (workspace / "input").mkdir(parents=True)
            (workspace / "input" / "train.csv").write_text("id,value\n")
            source = workspace / "scheduler_sources" / ("a" * 32)
            source.mkdir(parents=True)
            _link_candidate_input(source, workspace)
            self.assertFalse((source / "input").readlink().is_absolute())
            remounted = root / "remounted"
            remounted.mkdir()
            relocated_workspace = remounted / "workspace"
            workspace.rename(relocated_workspace)
            self.assertEqual(
                (relocated_workspace / "scheduler_sources" / ("a" * 32) / "input" /
                 "train.csv").read_text(), "id,value\n",
            )

    def test_eight_slot_ceiling_shares_four_cpu_cores(self) -> None:
        cfg = SimpleNamespace(start_cpu_id=0, cpu_number=4,
                              agent=SimpleNamespace(initial_drafts=5,
                                  search=SimpleNamespace(parallel_search_num=3)))
        with TemporaryDirectory(dir=Path.cwd() / ".cache", prefix="cap8_cpu4_") as temp:
            interpreter = Interpreter(
                working_dir=Path(temp), timeout=10,
                max_parallel_run=8, cfg=cfg,
            )
            result = interpreter._run_subprocess(
                'import os\nprint("AFFINITY", sorted(os.sched_getaffinity(0)))',
                "cpu_smoke",
            )
        self.assertIsNone(result.exc_type)
        self.assertIn(f"AFFINITY {sorted(os.sched_getaffinity(0))[:4]}",
                      "".join(result.term_out))

    def test_initial_draft_backlog_exceeds_gpu_slot_count(self) -> None:
        cfg = SimpleNamespace(
            start_cpu_id=0,
            cpu_number=6,
            agent=SimpleNamespace(
                initial_drafts=5,
                search=SimpleNamespace(parallel_search_num=3),
            ),
        )
        interpreter = Interpreter(
            working_dir=Path.cwd(), timeout=600,
            max_parallel_run=3, cfg=cfg,
        )
        # The former 1,200-second queue allowance caused a 31-minute client
        # deadline to kill a candidate after eight minutes of GPU execution.
        self.assertEqual(interpreter._candidate_queue_wait_seconds(), 3000)
        self.assertGreater(
            interpreter._candidate_queue_wait_seconds() + interpreter.timeout + 60,
            31 * 60,
        )


if __name__ == "__main__":
    unittest.main()
