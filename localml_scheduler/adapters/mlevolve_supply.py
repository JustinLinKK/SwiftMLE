"""Dependency-safe, bounded producer/GPU/review pipeline for MLEvolve."""

from __future__ import annotations

from dataclasses import dataclass
from contextlib import nullcontext
import json
import logging
import os
from pathlib import Path
import threading
import time
from typing import Callable

from engine import node_selection
from engine.conditions import should_trigger_branch_fusion
from localml_scheduler.experiment_progress import (
    CandidateProgress,
    TimeLimitDrainGuard,
)
from localml_scheduler.scheduler.candidate_supply import (
    CandidateReceipt,
    CandidateSupplyPipeline,
    SupplyResult,
)


logger = logging.getLogger("MLEvolve")


@dataclass(frozen=True, slots=True)
class _ParentClaim:
    node: object
    claimed: bool
    locked_drafts: tuple[object, ...] = ()


def run_decoupled_supply(
    *, agent: object, interpreter: object, cfg: object,
    exec_callback: Callable[..., object], save_run: Callable[..., None],
) -> SupplyResult:
    """Keep production, execution and outcome review off each other's slots.

    The agent's normal parent selector still decides expansions. A pending or
    unevaluated child is never a parent, and the bounded queue is not a node.
    """
    target = int(cfg.agent.steps)
    dynamic_width = (os.environ.get("LIGHTNING_SCHEDULER_DECISION_MODE") == "adaptive_fifo_v511"
                     and bool(os.environ.get("LIGHTNING_V511_CAMPAIGN_ID")))
    if dynamic_width:
        from localml_scheduler.scheduler.hardware_concurrency import LEGACY_CEILING
        producers = max(int(cfg.agent.search.parallel_search_num),
                        min(int(interpreter.max_parallel_run), LEGACY_CEILING))
    else:
        producers = int(cfg.agent.search.parallel_search_num)
    slots = int(interpreter.max_parallel_run)
    initial_drafts = min(int(cfg.agent.initial_drafts), target)
    if min(target, producers, slots) < 1:
        raise ValueError("Decoupled supply requires positive target, producers and slots")
    selection_lock = threading.Lock()
    save_lock = threading.Lock()
    trace_lock = threading.Lock()
    workspace = getattr(cfg, "workspace_dir", None)
    stage_trace = (
        Path(workspace) / "working" / "scheduler" / "stage_events.jsonl"
        if workspace is not None else None
    )
    if stage_trace is not None:
        stage_trace.parent.mkdir(parents=True, exist_ok=True)

    def record_stage(event: str, node_id: str | None = None, **details: object) -> None:
        if stage_trace is None:
            return
        payload = {
            "event": event, "wall_time_ns": time.time_ns(),
            "monotonic_ns": time.monotonic_ns(),
            "thread_id": threading.get_ident(),
            **({"node_id": node_id} if node_id is not None else {}),
            **details,
        }
        with trace_lock, stage_trace.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, sort_keys=True) + "\n")

    claimed_ids: set[str] = set()
    in_flight_locks: dict[str, tuple[str, tuple[object, ...]]] = {}
    initial_claims = 0

    def _release_node_locks(node_id: str) -> None:
        with selection_lock, agent.journal_lock:
            entry = in_flight_locks.pop(node_id, None)
            if entry is None:
                return
            claim_parent_id, locked_drafts = entry
            claimed_ids.discard(claim_parent_id)
            for child in locked_drafts:
                child.lock = False

    def select_parent() -> _ParentClaim | None:
        nonlocal initial_claims
        with selection_lock:
            if initial_claims < initial_drafts:
                initial_claims += 1
                return _ParentClaim(agent.virtual_root, False)
            with agent.journal_lock:
                # The normal tree selector locks a root draft even when it
                # descends and returns a grandchild (or an unready child).
                # Track only locks acquired by this selection, so another
                # producer's branch reservation is never released here.
                root_child_lock = getattr(agent.virtual_root, "child_count_lock", None)
                rejected_locks: list[tuple[object, ...]] = []
                with root_child_lock if root_child_lock is not None else nullcontext():
                    root_children = [
                        child for child in getattr(agent.virtual_root, "children", ())
                        if child.stage in ("draft", "fusion_draft")
                    ]
                    max_attempts = max(1, len(root_children) + 1)
                try:
                    for attempt in range(max_attempts):
                        unlocked_drafts = tuple(
                            child for child in root_children if not child.lock
                        )
                        parent = (
                            node_selection.select_with_soft_switch(agent)
                            if attempt == 0
                            else node_selection.select(agent, agent.virtual_root)
                        )
                        locked_drafts = tuple(
                            child for child in unlocked_drafts if child.lock
                        )
                        is_full_root = (
                            parent is agent.virtual_root
                            and parent.reached_child_limit(agent.scfg)
                            and not should_trigger_branch_fusion(agent)
                        )
                        unusable = (
                            is_full_root
                            or parent not in agent.journal.nodes
                            or getattr(parent, "pending_execution", False)
                            or str(parent.id) in claimed_ids
                        )
                        if not unusable:
                            claimed_ids.add(str(parent.id))
                            return _ParentClaim(parent, True, locked_drafts)
                        if not locked_drafts:
                            break
                        # Keep this busy branch locked during retries so UCT walks other branches.
                        rejected_locks.append(locked_drafts)
                    return None
                finally:
                    for drafts in rejected_locks:
                        for child in drafts:
                            child.lock = False

    def produce(claim: _ParentClaim):
        produced_node = None
        try:
            record_stage("generation_started", parent_id=str(claim.node.id))
            node = agent.step(
                exec_callback=exec_callback,
                node=claim.node,
                execute_immediately=False,
                force_root=claim.node is agent.virtual_root,
            )
            if node is agent.virtual_root or not getattr(node, "pending_execution", False):
                record_stage("generation_empty", parent_id=str(claim.node.id))
                return None
            record_stage("code_ready", str(node.id), parent_id=str(claim.node.id))
            prepare_predictor = getattr(interpreter, "prepare_predictor_advisory", None)
            if prepare_predictor is not None:
                prepare_predictor(node.code, str(node.id))
            prepare_advisory = getattr(interpreter, "prepare_a10g_advisory", None)
            if prepare_advisory is not None:
                prepare_advisory(node.code, str(node.id))
            record_stage("prediction_ready", str(node.id))
            if claim.claimed:
                with selection_lock:
                    in_flight_locks[str(node.id)] = (str(claim.node.id), claim.locked_drafts)
            produced_node = node
            return node
        finally:
            if claim.claimed and produced_node is None:
                with selection_lock, agent.journal_lock:
                    claimed_ids.discard(str(claim.node.id))
                    for child in claim.locked_drafts:
                        child.lock = False

    def execute(node: object) -> CandidateReceipt[str]:
        try:
            record_stage("execution_slot_acquired", str(node.id))
            raw = agent.execute_deferred_candidate(node, exec_callback)
        except BaseException:
            _release_node_locks(str(node.id))
            raise
        exc_info = getattr(raw, "exc_info", None)
        explicitly_unstarted = isinstance(exc_info, dict) and exc_info.get("scheduler_started") is False
        started = getattr(raw, "exc_type", None) != "PreflightRejected" and not explicitly_unstarted
        record_stage("execution_result", str(node.id), started=started,
                     exc_type=getattr(raw, "exc_type", None))
        return CandidateReceipt(
            str(node.id), started=started, terminal=started,
            buggy=started and getattr(raw, "exc_type", None) is not None,
            result=raw,
        )

    def finalize(node: object, receipt: CandidateReceipt[object]) -> bool:
        try:
            if not receipt.started:
                agent.discard_deferred_candidate(node, receipt.result)
                record_stage("discarded_unstarted", str(node.id))
                with save_lock, agent.journal_lock:
                    save_run(cfg, agent.journal)
                return False
            record_stage("review_started", str(node.id))
            evaluated = agent.finalize_deferred_node(node, receipt.result)
            record_stage("review_finished", str(node.id), buggy=bool(evaluated.is_buggy))
            with save_lock, agent.journal_lock:
                save_run(cfg, agent.journal)
            return bool(evaluated.is_buggy)
        finally:
            _release_node_locks(str(node.id))

    drain_guard = TimeLimitDrainGuard.from_agent(agent, cfg)
    with drain_guard:
        result = CandidateSupplyPipeline[_ParentClaim, object](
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
    if drain_guard.should_stop():
        logger.info(
            "Time limit reached; drained active training cleanly at %s/%s executed",
            progress.executed, target,
        )
    elif progress.executed != target or result.executed != target:
        raise RuntimeError(
            f"Supply/journal execution mismatch: {result.executed}/{progress.executed}/{target}"
        )
    logger.info(
        "Decoupled candidate supply completed: %s executed, %s preflight rejected",
        result.executed, result.preflight_rejected,
    )
    return result
