import atexit
import os
import sys
from pathlib import Path

LIGHTNING_ROOT = Path(__file__).resolve().parents[2]
if str(LIGHTNING_ROOT) not in sys.path:
    sys.path.insert(0, str(LIGHTNING_ROOT))

import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed, wait, FIRST_COMPLETED
from engine.agent_search import AgentSearch as Agent
from engine.executor import Interpreter
from localml_scheduler.adapters.codex_cli import CodexInvocationError
from localml_scheduler.experiment_progress import NoProgressGuard, TimeLimitDrainGuard
from llm.openai import LLMRetryExhausted
from engine.search_node import Journal
from omegaconf import OmegaConf
from rich.status import Status
from config import load_task_desc, prep_agent_workspace, save_run, load_cfg
from utils.visualization import journal_to_string_tree
from utils.seed import set_global_seed
from engine.coldstart import build_guidance_description
from utils.logging_config import setup_logging
from utils.candidate_progress import non_draft_candidate_progress
import torch



def run():
    cfg = load_cfg()
    if cfg.torch_hub_dir:
        torch.hub.set_dir(cfg.torch_hub_dir)
    set_global_seed(cfg.agent.seed)
    logger = setup_logging(cfg)
    logger.info(f'Starting run "{cfg.exp_name}"')

    task_desc = load_task_desc(cfg)

    if cfg.coldstart.use_coldstart:
        logger.info("Loading guidance from knowledge base")
        cfg.coldstart.description = build_guidance_description(cfg)
        logger.info(f"Guidance description: {cfg.coldstart.description}")

    with Status("Preparing agent workspace (copying and extracting files) ..."):
        prep_agent_workspace(cfg)

    global_step = 0

    def cleanup():
        if global_step == 0:
            shutil.rmtree(cfg.workspace_dir)

    atexit.register(cleanup)

    journal = Journal()
    agent = Agent(
        task_desc=task_desc,
        cfg=cfg,
        journal=journal,
    )

    interpreter = Interpreter(
        cfg.workspace_dir, **OmegaConf.to_container(cfg.exec), cfg=cfg  # type: ignore
    )

    global_step = len(journal)
    status = Status("[green]Generating code...")

    def exec_callback(*args, **kwargs):
        status.update("[magenta]Executing code...")
        res = interpreter.run(*args, **kwargs)
        status.update("[green]Generating code...")
        return res

    exec_callback.begin_speculation = getattr(interpreter, "begin_speculation", None)

    if os.environ.get("LIGHTNING_DECOUPLED_SUPPLY") == "1":
        from localml_scheduler.adapters.mlevolve_supply import run_decoupled_supply

        logger.info("Starting bounded producer/GPU/review candidate supply")
        run_decoupled_supply(
            agent=agent, interpreter=interpreter, cfg=cfg,
            exec_callback=exec_callback, save_run=save_run,
        )
        interpreter.cleanup_session(-1)
        return

    def step_task(node=None):
        if node:
            logger.info(f"[step_task] Processing node: {node.id}")
        else:
            logger.info(f"[step_task] Processing virtual root node.")
        return agent.step(exec_callback=exec_callback, node=node)

    v511_dynamic_width = (
        os.environ.get("LIGHTNING_SCHEDULER_DECISION_MODE") == "adaptive_fifo_v511"
        and bool(os.environ.get("LIGHTNING_V511_CAMPAIGN_ID"))
    )
    if v511_dynamic_width:
        from localml_scheduler.scheduler.hardware_concurrency import LEGACY_CEILING
        max_workers = max(cfg.agent.search.parallel_search_num,
                          min(interpreter.max_parallel_run, LEGACY_CEILING))
    else:
        max_workers = cfg.agent.search.parallel_search_num
    total_steps = cfg.agent.steps
    initial_draft_count = cfg.agent.initial_drafts
    parallel_initial_drafts = (
        os.environ.get("LIGHTNING_PARALLEL_INITIAL_DRAFTS") == "1"
        and max_workers > 1
    )
    logger.info(f"🚀 Search ThreadPool max_workers set to: {max_workers}; execution slots: {interpreter.max_parallel_run}")
    logger.info(
        "🎯 Initial draft count: %s (%s; execution pipelined)",
        initial_draft_count,
        "generated concurrently (experimental)" if parallel_initial_drafts else "generated sequentially",
    )

    lock = threading.Lock()
    completed = 0

    def execute_draft_node(node):
        try:
            executed_node = agent.execute_deferred_node(node, exec_callback)
            logger.info(f"✅ Draft node {executed_node.id} executed: metric={executed_node.metric.value}")
            return executed_node
        except Exception as e:
            logger.exception(f"❌ Exception during draft node {node.id} execution: {e}")
            if isinstance(e, (LLMRetryExhausted, CodexInvocationError, TypeError)):
                raise
            return None

    # Start the execution pool before generating drafts. Otherwise the GPU stays
    # idle until every initial draft has finished its (potentially slow) LLM review.
    drain_guard = TimeLimitDrainGuard.from_agent(agent, cfg)
    executor = ThreadPoolExecutor(max_workers=max_workers)
    futures = set()
    initial_journal_nodes = len(journal.nodes)
    pending_draft_nodes = []
    with drain_guard:
        if initial_draft_count > 0 and total_steps > 0 and not drain_guard.should_stop():
            logger.info(f"📝 Phase 1: Draft generation (code only, {initial_draft_count} drafts)")

            def step_task_generate_only():
                logger.info(f"[step_task_generate_only] Generating draft from virtual root")
                return agent.step(
                    exec_callback=exec_callback, node=None,
                    execute_immediately=False, force_root=True,
                )

            draft_count = min(initial_draft_count, total_steps)

            def submit_draft_execution(draft_idx, cur_node):
                if drain_guard.should_stop():
                    logger.info(f"⏱️  Time limit reached before executing draft {draft_idx + 1}; skipping start")
                    return
                pending_draft_nodes.append(cur_node)
                logger.info(f"✅ Draft {draft_idx + 1} code generated: node.id={cur_node.id}, added to virtual_root.children")
                futures.add(executor.submit(execute_draft_node, cur_node))
                logger.info(f"📤 Submitted draft execution during generation: {cur_node.id}")

            if parallel_initial_drafts:
                # Keep the execution pool distinct: an LLM request must never hold
                # a slot needed by an already generated candidate's GPU execution.
                with ThreadPoolExecutor(max_workers=min(max_workers, draft_count)) as generation_pool:
                    generation_futures = {
                        generation_pool.submit(step_task_generate_only): draft_idx
                        for draft_idx in range(draft_count)
                    }
                    for generation_future in as_completed(generation_futures):
                        draft_idx = generation_futures[generation_future]
                        try:
                            submit_draft_execution(draft_idx, generation_future.result())
                        except Exception as e:
                            logger.exception(f"❌ Exception during draft {draft_idx + 1} generation: {e}")
                            if isinstance(e, (LLMRetryExhausted, CodexInvocationError)):
                                interpreter.terminate_all_subprocesses()
                                executor.shutdown(wait=False, cancel_futures=True)
                                raise
            else:
                for draft_idx in range(draft_count):
                    if drain_guard.should_stop():
                        logger.info("⏱️  Time limit reached during draft generation; stopping new drafts")
                        break
                    try:
                        logger.info(f"🔨 Generating draft {draft_idx + 1}/{draft_count} (code only)")
                        cur_node = step_task_generate_only()
                        submit_draft_execution(draft_idx, cur_node)
                    except Exception as e:
                        logger.exception(f"❌ Exception during draft {draft_idx + 1} generation: {e}")
                        if isinstance(e, (LLMRetryExhausted, CodexInvocationError)):
                            interpreter.terminate_all_subprocesses()
                            executor.shutdown(wait=False, cancel_futures=True)
                            raise
                    except BaseException:
                        interpreter.terminate_all_subprocesses()
                        executor.shutdown(wait=False, cancel_futures=True)
                        raise

            logger.info(f"✅ Phase 1 complete: {len(pending_draft_nodes)} draft codes generated")

        if pending_draft_nodes or (completed < total_steps and not drain_guard.should_stop()) or futures:
            logger.info(f"🚀 Phase 2: Pipelined parallel execution")
            logger.info(f"   - Submitted draft executions: {len(pending_draft_nodes)}")
            logger.info(f"   - Remaining steps: {total_steps - completed}")

            no_progress = NoProgressGuard(
                journal_nodes=initial_journal_nodes,
                max_empty_completions=max(6, 2 * max_workers),
            )
            interrupted = False
            try:
                initial_step_tasks = min(max_workers, total_steps - completed) - len(futures)
                if initial_step_tasks > 0 and not drain_guard.should_stop():
                    for _ in range(initial_step_tasks):
                        if drain_guard.should_stop():
                            break
                        futures.add(executor.submit(step_task))
                        logger.info(f"📤 Submitted initial step_task to fill thread pool")

                while (completed < total_steps and not drain_guard.should_stop()) or futures:
                    if not futures:
                        if drain_guard.should_stop():
                            break
                        if no_progress.stalled:
                            raise RuntimeError(
                                f"Search produced no new journal node after "
                                f"{no_progress.empty_completions} completed tasks; "
                                f"only {completed}/{total_steps} candidates executed"
                            )
                        raise RuntimeError(
                            f"Only {completed}/{total_steps} candidates executed; "
                            "the search has no remaining work"
                        )
                    done, _ = wait(futures, return_when=FIRST_COMPLETED, timeout=1.0)

                    if not done:
                        continue  # timeout, no completed futures, retry (allows SIGINT/deadline handling)

                    for fut in done:
                        futures.remove(fut)
                        try:
                            cur_node = fut.result()
                            if cur_node:
                                logger.info(f"✅ Task completed: node_id={cur_node.id}, step={cur_node.step}, is_buggy={cur_node.is_buggy}, metric={cur_node.metric.value if cur_node.metric else 'N/A'}")
                            else:
                                logger.warning(f"⚠️  Task returned None (execution failed)")
                        except Exception as e:
                            logger.exception(f"❌ Exception during task execution: {e}")
                            if isinstance(e, (LLMRetryExhausted, CodexInvocationError, TypeError)):
                                raise
                            cur_node = None

                        with lock:
                            save_run(cfg, journal)
                            progress = non_draft_candidate_progress(journal)
                            completed = progress.executed
                            logger.info(
                                "Candidate progress: %s/%s executed, %s preflight rejected",
                                completed, total_steps, progress.preflight_rejected,
                            )
                            can_refill = no_progress.observe(journal_nodes=len(journal.nodes))
                            if completed == total_steps:
                                logger.info(journal_to_string_tree(journal))

                        if (
                            can_refill
                            and not drain_guard.should_stop()
                            and progress.should_submit(total_steps, len(futures))
                        ):
                            futures.add(executor.submit(step_task, cur_node))
                            logger.info(f"📤 Submitted next task based on node {cur_node.id if cur_node else 'None'}")
                        elif not can_refill:
                            logger.error(
                                "Search made no journal progress in %s completed tasks; "
                                "not refilling the worker pool",
                                no_progress.empty_completions,
                            )
                        logger.info(f"📊 Progress: {completed}/{total_steps} steps completed, {len(futures)} tasks running")
                if drain_guard.should_stop() and completed < total_steps:
                    logger.info(
                        "⏱️  Time limit reached; finished active training cleanly (%s/%s executed)",
                        completed, total_steps,
                    )
                    logger.info(journal_to_string_tree(journal))
            except KeyboardInterrupt:
                interrupted = True
                logger.info("KeyboardInterrupt received, terminating subprocesses and shutting down...")
                interpreter.terminate_all_subprocesses()
                executor.shutdown(wait=False, cancel_futures=True) if sys.version_info >= (3, 9) else executor.shutdown(wait=False)
                raise
            except Exception:
                interrupted = True
                interpreter.terminate_all_subprocesses()
                executor.shutdown(wait=False, cancel_futures=True)
                raise
            finally:
                if not interrupted:
                    executor.shutdown(wait=True)
        else:
            logger.info(f"✅ All steps completed in Phase 1 (total_steps={total_steps} <= initial_draft_count={initial_draft_count})")
            executor.shutdown(wait=True)

    interpreter.cleanup_session(-1)


if __name__ == "__main__":
    run()
