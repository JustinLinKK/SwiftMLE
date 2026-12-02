from __future__ import annotations

import os
from types import SimpleNamespace
import time
import unittest
from unittest.mock import patch

from utils.candidate_progress import non_draft_candidate_progress
from agents.prompts.impl_guideline import get_impl_guideline_from_agent


def node(stage: str, *, rejected: bool = False) -> SimpleNamespace:
    return SimpleNamespace(
        stage=stage, exec_time=1.0,
        exc_type="PreflightRejected" if rejected else None,
        is_buggy=True if rejected else False, code="print('candidate')",
    )


class MLEvolveCandidateProgressTest(unittest.TestCase):
    def test_fifty_non_draft_executions_are_required_after_five_drafts(self) -> None:
        journal = SimpleNamespace(nodes=[SimpleNamespace(stage="root", exec_time=None,
                                                         exc_type=None, is_buggy=None,
                                                         code=""),
                                         *[node("draft") for _ in range(5)],
                                         *[node("improve") for _ in range(49)]])
        progress = non_draft_candidate_progress(journal)
        self.assertEqual(progress.executed, 49)
        self.assertTrue(progress.should_submit(50, in_flight=0))
        journal.nodes.append(node("debug"))
        progress = non_draft_candidate_progress(journal)
        self.assertEqual(progress.executed, 50)
        self.assertFalse(progress.should_submit(50, in_flight=0))

    def test_rejected_candidate_is_not_counted_and_prompt_has_full_budget(self) -> None:
        journal = SimpleNamespace(nodes=[*[node("draft") for _ in range(5)],
                                         node("improve", rejected=True), node("improve")])
        progress = non_draft_candidate_progress(journal)
        self.assertEqual((progress.executed, progress.preflight_rejected), (1, 1))
        agent = SimpleNamespace(
            acfg=SimpleNamespace(time_limit=43200, target_wall_seconds=None,
                                 steps=50, expose_prediction=False,
                                 k_fold_validation=0),
            start_time=time.time(),
            cfg=SimpleNamespace(exec=SimpleNamespace(timeout=600),
                                pretrain_model_dir="",
                                data_dir="/work/datasets/petfinder-pawpularity-score/prepared/public"),
            current_step=6, journal=journal,
        )
        with patch.dict(os.environ, {"LIGHTNING_V511_PAIRED_TRAINING_EVIDENCE": "1"}):
            guideline = get_impl_guideline_from_agent(agent)
        self.assertIn("Steps left = 49", str(guideline))
        self.assertIn("Source-bound training evidence is a required part", str(guideline))
        self.assertIn("CandidateAdapter() constructible in a fresh process", str(guideline))
        self.assertIn("isolated predictor has no network access", str(guideline))


if __name__ == "__main__":
    unittest.main()
