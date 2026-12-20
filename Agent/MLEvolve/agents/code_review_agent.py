"""Code Review Agent: LLM-based code review and fix for node code."""

import logging
import os
import time
from typing import cast

from llm import FunctionSpec, query
from engine.search_node import SearchNode
from agents.prompts.validation_template_prompts import get_code_review_prompt
from agents.prompts import get_internet_clarification

from agents.coder.diff_coder import SearchReplacePatcher

logger = logging.getLogger("MLEvolve")

CODE_REVIEW_SPEC = FunctionSpec(
    name="submit_code_review",
    json_schema={
        "type": "object",
        "properties": {
            "needs_revision": {
                "type": "boolean",
                "description": (
                    "true if the code has issues that must be fixed "
                    "(metric mismatch, data leakage, or missing packages), "
                    "false if the code is correct."
                )
            },
            "reasoning": {
                "type": "string",
                "description": (
                    "CONCISE explanation in EXACTLY 2-4 sentences. Explain: "
                    "(1) what issues were found, (2) why they matter, (3) what will be fixed. "
                    "DO NOT write detailed analysis or step-by-step checks - keep it brief."
                )
            },
            "revised_code": {
                "type": ["string", "null"],
                "description": (
                    "ONLY if needs_revision=true: Provide targeted fixes using SEARCH/REPLACE diff format.\n\n"
                    "**REQUIRED FORMAT** (use this for each fix):\n"
                    "<<<<<<< SEARCH\n"
                    "[exact code to find - copy verbatim with exact indentation]\n"
                    "=======\n"
                    "[corrected code]\n"
                    ">>>>>>> REPLACE\n\n"
                    "**CRITICAL**: \n"
                    "- SEARCH block must match original code EXACTLY (character-by-character, including all spaces/tabs)\n"
                    "- Only include the specific buggy lines that need fixing\n"
                    "- Can provide multiple SEARCH/REPLACE blocks for different bugs\n"
                    "- Do NOT output complete code - only diff blocks\n"
                    "- Do NOT wrap output in markdown code fences (``` or ```python) - output raw diff only\n\n"
                    "If needs_revision=false: MUST be null (DO NOT output code)."
                )
            }
        },
        "required": ["needs_revision", "reasoning"]
    },
    description="Submit code review for search node solution."
)


def run(agent, node: SearchNode, *, static_report: dict | None = None) -> str:
    logger.debug(f"[review] node {node.id}")

    prompt = get_code_review_prompt(
        task_desc=agent.task_desc,
        code=node.code,
        exec_timeout_seconds=agent.cfg.exec.timeout,
    )
    internet_clarification = get_internet_clarification(getattr(agent.cfg, "pretrain_model_dir", ""))
    if "Instructions" not in prompt:
        prompt["Instructions"] = {}
    if os.environ.get("LIGHTNING_V511_PAIRED_TRAINING_EVIDENCE") == "1":
        from utils.paired_training_gate import missing_paired_evidence

        missing = missing_paired_evidence(node.code)
        prompt["Instructions"]["Paired training evidence review"] = [
            "The same rule applies in native and scheduled arms. Before approving, inspect the source for a top-level CandidateAdapter, a truthful literal V511_WORKLOAD_CONTRACT, a literal BATCH_TRAIN, and a fixed TRAIN_EPOCHS / STEPS_PER_EPOCH / TOTAL_OPTIMIZER_UPDATES plan using the actual training loader and exactly one unconditional optimizer.step() per batch.",
            "If a declaration is absent, needs_revision must be true. Revise the actual candidate code to expose its real model, optimizer, loss, loader, and batch through the adapter and declaration; keep its public validation protocol. Do not add a synthetic proxy, claim a scalar learning rate for multiple-rate groups, or claim an exact update budget for mixed-precision scaler skips.",
            "CandidateAdapter() must be constructible before main() and cannot read working outputs that main() creates later. Source import must not execute preprocessing or training. The training loader must use the same public rows and batch count on CPU and GPU, without a CPU-only subset. The contract's top-level keys are version, mode, entry, adapter, loss and training; for adapter loss use only {'kind': 'candidate_adapter_training_step'}, and put optimizer {'name': 'adamw' or 'adam' or 'sgd', 'lr': literal, ...}, scheduler {'name': ...}, and backend inside training.",
            "The isolated predictor has no network access. Unless the source names a verified local pretrained weight file used by both the actual training path and adapter, use pretrained=False in both. Do not approve a source that tries to download weights during adapter model construction. TRAIN_EPOCHS must be one positive integer literal shared by CPU and GPU, never a conditional expression.",
            "If the current design cannot provide truthful evidence, say so in reasoning and do not approve it. The caller must reject unsupported code before execution; an unsupported source cannot demonstrate dynamic N.",
            *(["Source gate currently rejects: " + ", ".join(missing) + ". Repair the real candidate before approval."] if missing else []),
        ]
    warnings = (static_report or {}).get("warnings") or []
    if warnings:
        prompt["Instructions"]["Static checker advisories"] = [
            "These are possible issues, not confirmed failures; inspect the code before changing it.",
            *[str(item.get("message", "")) for item in warnings if isinstance(item, dict)],
        ]
    startup_failure = (static_report or {}).get("startup_failure")
    if isinstance(startup_failure, dict):
        diags = []
        for d in (startup_failure.get("diagnostics") or []):
            if not (isinstance(d, dict) and d.get("message")):
                continue
            line = f"{d.get('code', 'RUN001')}: {d.get('message', '')}"
            ev = d.get("evidence") or {}
            if isinstance(ev, dict):
                if ev.get("good_pattern"):
                    line += f" | Good pattern: {ev['good_pattern']}"
                if ev.get("fix_hint"):
                    line += f" | Fix: {ev['fix_hint']}"
            diags.append(line)
        prompt["Instructions"]["Confirmed CPU startup failure"] = [
            "CPU preflight already executed this candidate in isolation and observed a confirmed failure BEFORE GPU scheduling.",
            "You MUST set needs_revision=true and repair the root cause with a SEARCH/REPLACE diff (for example, avoid unavailable tokenizers like `tiktoken` via `use_fast=False` or a local installed tokenizer, or fix broken tokenizer/dataset/model APIs).",
            *(diags[:6] or [f"checker_status={startup_failure.get('checker_status')}"]),
        ]
    if "Implementation guideline" in prompt["Instructions"]:
        prompt["Instructions"]["Implementation guideline"].extend(internet_clarification)
    else:
        prompt["Instructions"]["⚠️ Internet Access Clarification"] = internet_clarification

    use_diff_for_review = agent.acfg.use_diff_mode
    max_retries = 3

    for attempt in range(max_retries):
        try:
            if attempt > 0:
                logger.info(f"Code review retry attempt {attempt + 1}/{max_retries} for node {node.id}")
                time.sleep(5)

            review_response = cast(
                dict,
                query(
                    system_message=prompt,
                    user_message=None,
                    func_spec=CODE_REVIEW_SPEC,
                    model=agent.acfg.code.model,
                    temperature=agent.acfg.code.temp,
                    cfg=agent.cfg
                ),
            )

            needs_revision = review_response.get("needs_revision", False)
            reasoning = review_response.get("reasoning", "")
            revised_code = review_response.get("revised_code")
            logger.info(f"Code review for node {node.id}: needs_revision={needs_revision}")
            logger.info(f"Reasoning: {reasoning}", extra={"verbose": True})

            if needs_revision:
                if revised_code and revised_code.strip():
                    if use_diff_for_review and (
                        "<<<<<<< SEARCH" in revised_code or "< SEARCH" in revised_code
                        ):
                        try:
                            logger.info("Code review returned diff format, applying patch")
                            patcher = SearchReplacePatcher()
                            patched_code, count = patcher.apply_patch(
                                revised_code, node.code, strict=False
                            )
                            if count > 0 and patched_code and patched_code != node.code:
                                logger.info(f"Successfully applied {count} review patch(es)")
                                return patched_code.strip()
                            logger.warning(
                                f"Diff patch failed (count={count}), keeping original code to avoid writing raw diff to runfile"
                            )
                            return node.code
                        except Exception as e:
                            logger.warning(
                                f"Failed to apply diff patch in code review: {e}, keeping original code to avoid writing raw diff to runfile"
                            )
                            return node.code
                    else:
                        # Full code revision (original behavior)
                        if use_diff_for_review:
                            return node.code
                        else:
                            logger.info("Using revised code from reviewer")
                            return revised_code.strip()

                if attempt < max_retries - 1:
                    logger.warning(f"Code review violation: needs_revision=True but revised_code is empty/None - Will retry ({attempt + 1}/{max_retries})")
                    logger.info(f"Reasoning detail: {reasoning}", extra={"verbose": True})
                    continue
                logger.error(f"Code review violation: needs_revision=True but revised_code is empty/None - Max retries reached, returning original code")
                logger.info(f"Reasoning detail: {reasoning}", extra={"verbose": True})
                return node.code

            if revised_code is not None and revised_code.strip():
                logger.warning(
                    "Code review warning: needs_revision=False but revised_code was provided. "
                    "Ignoring revised_code and using original code."
                )
            logger.info("Code approved, using original code")
            return node.code

        except Exception as e:
            error_msg = f"Code review failed with exception: {e}"
            if attempt < max_retries - 1:
                logger.warning(f"{error_msg} - Will retry (attempt {attempt + 1}/{max_retries})")
                continue
            logger.error(f"{error_msg} - Max retries reached, returning original code")
            return node.code

    logger.error("Code review: Unexpected exit from retry loop, returning original code")
    return node.code
