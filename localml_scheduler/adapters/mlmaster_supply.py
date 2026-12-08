"""Bounded ML-Master producer/executor/reviewer handoff."""

from __future__ import annotations

from collections import deque
import json
import os
from pathlib import Path
import threading
import time
from typing import Callable

from utils.llm_caller import EmptyModelResponseError

from localml_scheduler.experiment_progress import (
    CandidateProgress,
    TimeLimitDrainGuard,
)
from localml_scheduler.scheduler.candidate_supply import (
    CandidateReceipt,
    CandidateSupplyPipeline,
    SupplyResult,
)


def run_decoupled_supply(
    *, agent: object, interpreter: object, cfg: object,
    exec_callback: Callable[..., object], save_run: Callable[..., None],
) -> SupplyResult:
    """Produce code while the scheduler runs earlier candidates on one GPU."""
    target = int(cfg.agent.steps)
    dynamic_width = (os.environ.get("LIGHTNING_SCHEDULER_DECISION_MODE") == "adaptive_fifo_v511"
                     and bool(os.environ.get("LIGHTNING_V511_CAMPAIGN_ID")))
    producers = max(int(cfg.agent.search.parallel_search_num), 6) if dynamic_width else int(cfg.agent.search.parallel_search_num)
    slots = 6 if dynamic_width else int(interpreter.max_parallel_run)
    initial_drafts = min(int(cfg.agent.search.num_drafts), target)
    selection_lock = threading.Lock()
    save_lock = threading.Lock()
    trace_lock = threading.Lock()
    workspace = getattr(cfg, "workspace_dir", None)
    stage_trace = (
        Path(workspace) / "working/scheduler/stage_events.jsonl"
        if workspace is not None else None
    )
    if stage_trace is not None:
        stage_trace.parent.mkdir(parents=True, exist_ok=True)
    drafts_claimed = 0
    consecutive_empty_responses = 0
    claimed_ids: set[str] = set()
    continuations = deque()

    def record_stage(event: str, node_id: str | None = None, **details: object) -> None:
        if stage_trace is None:
            return
        payload = {
            "event": event,
            "wall_time_ns": time.time_ns(),
            "monotonic_ns": time.monotonic_ns(),
            "thread_id": threading.get_ident(),
            **({"node_id": node_id} if node_id is not None else {}),
            **details,
        }
        with trace_lock, stage_trace.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, sort_keys=True) + "\n")

    def select_parent():
        nonlocal drafts_claimed
        with selection_lock:
            if drafts_claimed < initial_drafts:
                drafts_claimed += 1
                return agent.virtual_root
            if getattr(agent.virtual_root, "expected_child_count", initial_drafts) < initial_drafts:
                return None
            while continuations:
                parent = continuations.popleft()
                if getattr(parent, "step", None) is not None and getattr(parent, "is_buggy", None) is not None:
                    parent_id = str(parent.id)
                    if parent_id in claimed_ids:
                        continue
                    claimed_ids.add(parent_id)
                    return parent
            with agent.journal_lock:
                parent = agent.select(agent.virtual_root)
                if parent is None or parent is agent.virtual_root:
                    return None
                if getattr(parent, "step", None) is None or getattr(parent, "is_buggy", None) is None:
                    return None
            if str(parent.id) in claimed_ids:
                return None
            claimed_ids.add(str(parent.id))
            return parent

    def produce(parent):
        nonlocal drafts_claimed, consecutive_empty_responses
        try:
            record_stage("generation_started", parent_id=str(parent.id))
            try:
                candidate = agent.generate_candidate(parent)
            except EmptyModelResponseError:
                with selection_lock:
                    consecutive_empty_responses += 1
                    if parent is agent.virtual_root:
                        drafts_claimed -= 1
                    fail_closed = consecutive_empty_responses >= 3
                record_stage("generation_empty_model_response", parent_id=str(parent.id))
                if fail_closed:
                    raise
                return None
            if candidate is not None:
                with selection_lock:
                    consecutive_empty_responses = 0
            if candidate is None and parent is agent.virtual_root:
                with selection_lock:
                    drafts_claimed -= 1
            if candidate is None:
                record_stage("generation_empty", parent_id=str(parent.id))
                return None
            record_stage("code_ready", str(candidate.id), parent_id=str(parent.id))
            plugins = getattr(agent, "plugins", None)
            prepare = getattr(plugins, "prepare_candidate", None)
            if prepare is not None:
                prepare(candidate.code, str(candidate.id))
            record_stage("prediction_ready", str(candidate.id))
            return candidate
        finally:
            if parent is not agent.virtual_root:
                with selection_lock:
                    claimed_ids.discard(str(parent.id))

    def execute(node) -> CandidateReceipt[str]:
        record_stage("execution_slot_acquired", str(node.id))
        raw = agent.execute_candidate(node, exec_callback)
        info = getattr(raw, "exc_info", None)
        unstarted = (
            getattr(raw, "exc_type", None) == "PreflightRejected"
            or isinstance(info, dict) and info.get("scheduler_started") is False
        )
        record_stage(
            "execution_result", str(node.id), started=not unstarted,
            exc_type=getattr(raw, "exc_type", None),
        )
        return CandidateReceipt(
            node_id=str(node.id), started=not unstarted, terminal=not unstarted,
            buggy=not unstarted and getattr(raw, "exc_type", None) is not None,
            result=raw,
        )

    def finalize(node, receipt: CandidateReceipt[object]) -> bool:
        nonlocal drafts_claimed
        if not receipt.started:
            agent.discard_candidate(node, receipt.result)
            record_stage("discarded_unstarted", str(node.id))
            if node.parent is agent.virtual_root:
                with selection_lock:
                    drafts_claimed -= 1
            with save_lock, agent.journal_lock:
                save_run(cfg, agent.journal)
            return False
        record_stage("review_started", str(node.id))
        evaluated = agent.finalize_candidate(node, receipt.result)
        record_stage("review_finished", str(node.id), buggy=bool(evaluated.is_buggy))
        if not getattr(evaluated, "supply_return_root", True):
            with selection_lock:
                continuations.append(evaluated)
        with save_lock, agent.journal_lock:
            save_run(cfg, agent.journal)
        return bool(evaluated.is_buggy)

    drain_guard = TimeLimitDrainGuard.from_agent(agent, cfg)
    with drain_guard:
        result = CandidateSupplyPipeline(
            target_executed=target,
            generation_workers=producers,
            execution_slots=slots,
            max_prefetch=slots,
            should_stop=drain_guard.should_stop,
            select_parent=select_parent,
            produce=produce,
            candidate_id=lambda node: str(node.id),
            execute=execute,
            finalize=finalize,
        ).run()
    progress = CandidateProgress.from_journal(agent.journal)
    if not drain_guard.should_stop() and (progress.executed != target or result.executed != target):
        raise RuntimeError(
            f"Supply/journal execution mismatch: {result.executed}/{progress.executed}/{target}"
        )
    return result
