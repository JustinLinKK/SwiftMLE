import logging
from . import gemini as _gemini
from . import openai as _openai
from .gemini import FunctionSpec, OutputType, PromptType, compile_prompt_to_md
from config import Config
from HWKD.hwkg.routing import with_hardware_prompt
from localml_scheduler.adapters.agy_cli import run_agy
from localml_scheduler.adapters.codex_cli import run_codex
logger = logging.getLogger("MLEvolve")

_CLI_BACKENDS = {
    "gpt-6-luna": run_codex,
    "gemini-4-hydrogen-medium": run_agy,
}


def _format_cli_prompt(
    system_message: str | None,
    user_message: str | None,
    func_spec: FunctionSpec | None = None,
) -> str:
    sections = ["Use only the supplied prompt; do not inspect files or call tools."]
    if system_message:
        sections.append(f"SYSTEM:\n{system_message}")
    if user_message:
        sections.append(f"USER:\n{user_message}")
    if func_spec:
        sections.append(f"Return a JSON object for {func_spec.name}: {func_spec.description}")
    return "\n\n".join(sections)


def _provider(model: str) -> str:
    """Use Gemini backend for model names starting with 'gemini', else OpenAI-compatible (e.g. Qwen)."""
    return "gemini" if (model or "").lower().startswith("gemini") else "openai"


def query(
    system_message: PromptType | None,
    user_message: PromptType | None,
    model: str,
    temperature: float | None = None,
    max_tokens: int | None = None,
    func_spec: FunctionSpec | None = None,
    cfg:Config=None,
    **model_kwargs,
) -> OutputType:
    """
    General LLM query for various backends with a single system and user message.
    Supports function calling for some backends.

    Args:
        system_message (PromptType | None): Uncompiled system message (will generate a message following the OpenAI/Anthropic format)
        user_message (PromptType | None): Uncompiled user message (will generate a message following the OpenAI/Anthropic format)
        model (str): string identifier for the model to use (e.g. "gemini-3-pro-preview")
        temperature (float | None, optional): Temperature to sample at. Defaults to the model-specific default.
        max_tokens (int | None, optional): Maximum number of tokens to generate. Defaults to the model-specific max tokens.
        func_spec (FunctionSpec | None, optional): Optional FunctionSpec object defining a function call. If given, the return value will be a dict.

    Returns:
        OutputType: A string completion if func_spec is None, otherwise a dict with the function call details.
    """

    model_kwargs = model_kwargs | {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    logger.info("---Querying model---", extra={"verbose": True})
    system_message = compile_prompt_to_md(system_message) if system_message else None
    if system_message:
        if len(system_message) > 1000:
            logger.info(f"system: {system_message[-1000:]}", extra={"verbose": True})
        else:
            logger.info(f"system: {system_message}", extra={"verbose": True})
    user_message = compile_prompt_to_md(user_message) if user_message else None
    if user_message:
        if len(user_message) > 1000:
            logger.info(f"user: {user_message[-1000:]}", extra={"verbose": True})
        else:
            logger.info(f"user: {user_message}", extra={"verbose": True})
    if func_spec:
        logger.info(f"function spec: {func_spec.to_dict()}", extra={"verbose": True})

    if model in _CLI_BACKENDS:
        prompt_text = _format_cli_prompt(system_message, user_message, func_spec)
        result = _CLI_BACKENDS[model](
            prompt_text,
            schema=func_spec.json_schema if func_spec else None,
            cwd=cfg.workspace_dir,
        )
        logger.info(
            "LLM_TIMING kind=query model=%s elapsed_seconds=%.3f input_tokens=%d output_tokens=%d input_chars=%d",
            model,
            float(getattr(result, "duration_seconds", 0.0)),
            int(getattr(result, "input_tokens", 0)),
            int(getattr(result, "output_tokens", 0)),
            len(system_message or "") + len(user_message or ""),
        )
        return result.data if func_spec else result.text

    provider = _provider(model)
    if provider == "openai":
        output, req_time, in_tok_count, out_tok_count, info = _openai.query(
            system_message=system_message,
            user_message=user_message,
            func_spec=func_spec,
            cfg=cfg,
            **model_kwargs,
        )
    else:
        output, req_time, in_tok_count, out_tok_count, info = _gemini.query(
            system_message=system_message,
            user_message=user_message,
            func_spec=func_spec,
            cfg=cfg,
            **model_kwargs,
        )
    logger.info(
        "LLM_TIMING kind=query model=%s elapsed_seconds=%.3f input_tokens=%d output_tokens=%d input_chars=%d",
        model,
        req_time,
        in_tok_count,
        out_tok_count,
        len(system_message or "") + len(user_message or ""),
    )
    logger.info("---Query complete---", extra={"verbose": True})

    return output


@with_hardware_prompt
def generate(
    prompt,
    cfg,
    temperature=None,
    max_tokens=None,
    stop_tokens=None,
    json_schema=None,
    max_retries=20,
    retry_delay=3,
):
    """Streaming text generation. Dispatches to Gemini or OpenAI-compatible backend by cfg.agent.code.model."""
    model = getattr(cfg.agent.code, "model", "") or ""
    if model in _CLI_BACKENDS:
        messages = _openai._prompt_to_messages(prompt, model=model)
        body = (
            messages[0]["content"]
            if len(messages) == 1 and messages[0]["role"] == "user"
            else "\n\n".join(f"{message['role'].upper()}:\n{message['content']}" for message in messages)
        )
        cli_prompt = (
            f"Use only the supplied prompt; do not inspect files or call tools.\n\n{body}"
            if model == "gemini-4-hydrogen-medium"
            else body
        )
        result = _CLI_BACKENDS[model](cli_prompt, schema=json_schema, cwd=cfg.workspace_dir)
        logger.info(
            "LLM_TIMING kind=generate model=%s elapsed_seconds=%.3f input_tokens=%d output_tokens=%d input_chars=%d",
            model,
            float(getattr(result, "duration_seconds", 0.0)),
            int(getattr(result, "input_tokens", 0)),
            int(getattr(result, "output_tokens", 0)),
            len(cli_prompt),
        )
        return result.text
    if _provider(model) == "openai":
        return _openai.generate(
            prompt=prompt,
            cfg=cfg,
            temperature=temperature,
            max_tokens=max_tokens,
            stop_tokens=stop_tokens,
            json_schema=json_schema,
            max_retries=max_retries,
            retry_delay=retry_delay,
        )
    return _gemini.generate(
        prompt=prompt,
        cfg=cfg,
        temperature=temperature,
        max_tokens=max_tokens,
        stop_tokens=stop_tokens,
        json_schema=json_schema,
        max_retries=max_retries,
        retry_delay=retry_delay,
    )
