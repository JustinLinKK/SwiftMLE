import atexit
import logging
import os
import sys
from pathlib import Path

LIGHTNING_ROOT = Path(__file__).resolve().parents[2]
if str(LIGHTNING_ROOT) not in sys.path:
    sys.path.insert(0, str(LIGHTNING_ROOT))

import backend
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed, wait, FIRST_COMPLETED
from agent.mcts_agent import MCTSAgent as Agent, NoReadyParentError
from interpreter.interpreter_parallel import Interpreter
from search.journal import Journal
from search.node import Node
from omegaconf import OmegaConf
from rich.columns import Columns
from rich.console import Group
from rich.padding import Padding
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TextColumn,
    TimeRemainingColumn,
)
from rich.text import Text
from rich.markdown import Markdown
from rich.status import Status
from rich.tree import Tree
from utils.config_mcts import load_task_desc, prep_agent_workspace, save_run, load_cfg
from plugins import PluginManager
from localml_scheduler.experiment_progress import (
    CandidateProgress,
    TimeLimitDrainGuard,
)
from utils.llm_caller import EmptyModelResponseError

class VerboseFilter(logging.Filter):
    """
    Filter (remove) logs that have verbose attribute set to True
    """

    def filter(self, record):
        return not (hasattr(record, "verbose") and record.verbose)


def journal_to_rich_tree(journal: Journal):
    best_node = journal.get_best_node()

    def append_rec(node: Node, tree):
        if node.is_buggy:
            s = "[red]◍ bug"
        else:
            style = "bold " if node is best_node else ""
            metric = node.metric.value
            score = f"{metric:.3f}" if metric is not None else "unscored"

            if node is best_node:
                s = f"[{style}green]● {score} (best)"
            else:
                s = f"[{style}green]● {score}"

        subtree = tree.add(s)
        for child in node.children:
            append_rec(child, subtree)

    tree = Tree("[bold blue]Solution tree")
    for n in journal.draft_nodes:
        append_rec(n, tree)
    return tree


def journal_to_string_tree(journal: Journal) -> str:
    best_node = journal.get_best_node()
    tree_str = "Solution tree\n"

    def append_rec(node: Node, level: int):
        nonlocal tree_str
        indent = "  " * level
        if node.is_buggy:
            s = f"{indent}◍ bug (ID: {node.id})\n"
        else:
            # support for multiple markers; atm only "best" is supported
            markers = []
            if node is best_node:
                markers.append("best")
            marker_str = " & ".join(markers)
            metric = node.metric.value
            score = f"{metric:.3f}" if metric is not None else "unscored"
            if marker_str:
                s = f"{indent}● {score} ({marker_str}) (ID: {node.id})\n"
            else:
                s = f"{indent}● {score} (ID: {node.id})\n"
        tree_str += s
        for child in node.children:
            append_rec(child, level + 1)

    for n in journal.draft_nodes:
        append_rec(n, 0)

    return tree_str


def run():
    cfg = load_cfg()
    plugins = PluginManager(cfg)
    atexit.register(plugins.close)
    log_format = "[%(asctime)s] %(levelname)s: %(message)s"
    logging.basicConfig(
        level=getattr(logging, cfg.log_level.upper()), format=log_format, handlers=[]
    )
    # dont want info logs from httpx
    httpx_logger: logging.Logger = logging.getLogger("httpx")
    httpx_logger.setLevel(logging.WARNING)

    logger = logging.getLogger("ml-master")
    # save logs to files as well, using same format
    cfg.log_dir.mkdir(parents=True, exist_ok=True)

    # we'll have a normal log file and verbose log file. Only normal to console
    file_handler = logging.FileHandler(cfg.log_dir / "ml-master.log")
    file_handler.setFormatter(logging.Formatter(log_format))
    file_handler.addFilter(VerboseFilter())

    verbose_file_handler = logging.FileHandler(cfg.log_dir / "ml-master.verbose.log")
    verbose_file_handler.setFormatter(logging.Formatter(log_format))

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(logging.Formatter(log_format))
    console_handler.addFilter(VerboseFilter())

    logger.addHandler(file_handler)
    logger.addHandler(verbose_file_handler)
    logger.addHandler(console_handler)

    logger.info(f'Starting run "{cfg.exp_name}"')

    task_desc = load_task_desc(cfg)
    task_desc_str = backend.compile_prompt_to_md(task_desc)

    with Status("Preparing agent workspace (copying and extracting files) ..."):
        prep_agent_workspace(cfg)

    if cfg.agent.steerable_reasoning == True:
        logger.warning("Steerable reasoning is enabled, please make sure your open sourced model api support `client.compeletion.create()`, otherwise the process may fail")
        if "gpt" in cfg.agent.code.model or "gemini" in cfg.agent.code.model or "claude" in cfg.agent.code.model:
            logger.warning("Steerable reasoning does not support close sourced models, please set steerable reasoning to false")
            raise ValueError("Steerable reasoning does not support close sourced models, please set steerable reasoning to false")
    
    if cfg.agent.check_format == True:
        logger.warning("Check format is enabled, please make sure you have launched the server, or this step will be skipped")


    journal = Journal()
    agent = Agent(
        task_desc=task_desc,
        cfg=cfg,
        journal=journal,
        plugins=plugins,
    )

    interpreter = Interpreter(
        cfg.workspace_dir, **OmegaConf.to_container(cfg.exec), cfg=cfg  # type: ignore
    )
    v511_dynamic_width = (
        os.environ.get("LIGHTNING_SCHEDULER_DECISION_MODE") == "adaptive_fifo_v511"
        and bool(os.environ.get("LIGHTNING_V511_CAMPAIGN_ID"))
    )
    # Keep the original YAML untouched. For v5.1.1, these are producer and
    # socket capacities; the controller chooses the actual FIFO width.
    supply_capacity = 6 if v511_dynamic_width else interpreter.max_parallel_run
    execution_slots = threading.BoundedSemaphore(supply_capacity)

    global_step = len(journal)
    prog = Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(bar_width=20),
        MofNCompleteColumn(),
        TimeRemainingColumn(),
    )
    status = Status("[green]Generating code...")
    prog.add_task("Progress:", total=cfg.agent.steps, completed=global_step)

    def exec_callback(*args, **kwargs):
        status.update("[magenta]Executing code...")
        try:
            with execution_slots:
                return plugins.execute(
                    code=args[0] if args else kwargs["code"],
                    node_id=str(args[1] if len(args) > 1 else kwargs["id"]),
                    default_execute=lambda: interpreter.run(*args, **kwargs),
                )
        finally:
            status.update("[green]Generating code...")

    if os.environ.get("LIGHTNING_DECOUPLED_SUPPLY") == "1":
        from localml_scheduler.adapters.mlmaster_supply import run_decoupled_supply

        run_decoupled_supply(
            agent=agent, interpreter=interpreter, cfg=cfg,
            exec_callback=exec_callback, save_run=save_run,
        )
        interpreter.cleanup_session(-1)
        plugins.close()
        return

    def step_task(node=None):
        if node:
            logger.info(f"[step_task] Processing node: {node.id}")
        else:
            logger.info(f"[step_task] Processing virtual root node.")
        return agent.step(exec_callback=exec_callback, node=node)
    
    max_workers = max(cfg.agent.search.parallel_search_num, supply_capacity) if v511_dynamic_width else cfg.agent.search.parallel_search_num
    total_steps = cfg.agent.steps
    drain_guard = TimeLimitDrainGuard.from_agent(agent, cfg)

    with drain_guard, ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = set()
        for _ in range(min(max_workers, total_steps)):
            if drain_guard.should_stop():
                break
            futures.add(executor.submit(step_task))
        completed = 0
        consecutive_empty_responses = 0
        lock = threading.Lock()
        while (completed < total_steps and not drain_guard.should_stop()) or futures:
            if not futures:
                if drain_guard.should_stop():
                    break
                raise RuntimeError(
                    f"Only {completed}/{total_steps} candidates executed; "
                    "the search has no remaining work"
                )

            done, _ = wait(futures, return_when=FIRST_COMPLETED, timeout=1.0)
            if not done:
                continue

            for fut in done:
                futures.remove(fut)
                try:
                    cur_node = fut.result()
                    consecutive_empty_responses = 0
                    logger.info(f"current node count is {completed}, current node.id is {cur_node.id}")
                except NoReadyParentError:
                    # A different in-flight candidate may make a parent eligible
                    # after its execution and review finish. Do not create a
                    # grandchild of an unreviewed candidate or count a phantom node.
                    logger.info("No evaluated search parent is ready; waiting for in-flight work")
                    continue
                except EmptyModelResponseError:
                    consecutive_empty_responses += 1
                    if consecutive_empty_responses >= 3:
                        logger.exception("Three consecutive empty model responses; failing closed")
                        interpreter.cleanup_session(-1)
                        plugins.close()
                        raise
                    logger.warning(
                        "Empty model response %s/3; selecting another draft without counting a node",
                        consecutive_empty_responses,
                    )
                    progress = CandidateProgress.from_journal(journal)
                    if not drain_guard.should_stop() and progress.should_submit(total_steps, len(futures)):
                        futures.add(executor.submit(step_task))
                    continue
                except Exception as e:
                    logger.exception(f"Exception during step_task execution: {e}")
                    interpreter.cleanup_session(-1)
                    plugins.close()
                    raise

                with lock:
                    save_run(cfg, journal)
                    progress = CandidateProgress.from_journal(journal)
                    completed = progress.executed
                    logger.info(
                        "Candidate progress: %s/%s executed, %s preflight rejected",
                        completed, total_steps, progress.preflight_rejected,
                    )
                    if completed == total_steps:
                        logger.info(journal_to_string_tree(journal))

                if not drain_guard.should_stop() and progress.should_submit(total_steps, len(futures)):
                    futures.add(executor.submit(step_task, cur_node))

        if drain_guard.should_stop() and completed < total_steps:
            logger.info(
                "Time limit reached; finished active training cleanly (%s/%s executed)",
                completed, total_steps,
            )
            logger.info(journal_to_string_tree(journal))
        
    interpreter.cleanup_session(-1)
    plugins.close()


if __name__ == "__main__":    
    run()
