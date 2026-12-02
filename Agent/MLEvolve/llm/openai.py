"""OpenAI-compatible API backend (query + generate). Supports Qwen API and any OpenAI-compatible endpoint."""

import json
import logging
import re
import time
from typing import Any

import jsonschema
from openai import OpenAI

from config import Config
from .gemini import FunctionSpec, compile_prompt_to_md
from .model_profiles import get_profile, supports_json_schema, thinking_json_incompatible, supports_tool_choice_required, get_thinking_extra_body

logger = logging.getLogger("MLEvolve")


class LLMRetryExhausted(RuntimeError):
    """The provider failed every permitted generation attempt."""


def _strip_markdown_fences(args: str) -> str:
    """Remove markdown code fences that LLMs sometimes append inside JSON string values."""
    cleaned = re.sub(r'\\n```[a-z]*\s*("?\s*\}?\s*)$', r'\1', args.rstrip())
    cleaned = cleaned.rstrip()
    if not cleaned.endswith('}'):
        if not cleaned.endswith('"'):
            cleaned += '"'
        cleaned += '}'
    return cleaned


def _parse_json_args(args: str) -> dict:
    """Parse function call arguments, tolerating Python literals and markdown fences."""
    # 1. Fast path: valid JSON as-is
    try:
        return json.loads(args)
    except json.JSONDecodeError:
        pass

    # 2. Try stripping markdown fences
    try:
        cleaned = _strip_markdown_fences(args)
        if cleaned != args:
            result = json.loads(cleaned)
            logger.warning("Fixed malformed function args by stripping markdown code fences")
            return result
    except json.JSONDecodeError:
        pass

    # 3. Normalize Python literals (None/True/False) outside quoted strings
    parts = re.split(r'("(?:[^"\\]|\\.)*")', args)
    normalized = []
    for part in parts:
        if part.startswith('"'):
            normalized.append(part)
        else:
            part = re.sub(r'\bNone\b', 'null', part)
            part = re.sub(r'\bTrue\b', 'true', part)
            part = re.sub(r'\bFalse\b', 'false', part)
            normalized.append(part)
    normalized_str = ''.join(normalized)

    try:
        return json.loads(normalized_str)
    except json.JSONDecodeError:
        pass

    # 4. Normalized + strip markdown fences
    cleaned = _strip_markdown_fences(normalized_str)
    return json.loads(cleaned)

# Return type aligned with gemini.query
OutputType = str | dict


def _stage_config_for_model(cfg: Config, model: str):
    """Return code or feedback config depending on which model is being used."""
    if cfg.agent.code.model == model:
        return cfg.agent.code
    return cfg.agent.feedback


def _build_messages(system_message: str | None, user_message: str | None, model: str = "") -> list[dict[str, str]]:
    # Anthropic API (Claude) requires the messages array to contain at least
    # one user-role message; system is a separate top-level field. When only
    # system_message is provided, the OpenAI-compat proxy converts
    # [{role: system}] -> system="...", messages=[] which Anthropic rejects
    # with "field messages is required". Promote system to user in that case.
    is_claude = (model or "").lower().startswith("claude")
    if is_claude and system_message and not user_message:
        return [{"role": "user", "content": system_message}]

    messages = []
    if system_message:
        messages.append({"role": "system", "content": system_message})
    if user_message:
        messages.append({"role": "user", "content": user_message})
    return messages


def query(
    system_message: str | None,
    user_message: str | None,
    func_spec: FunctionSpec | None = None,
    cfg: Config | None = None,
    **model_kwargs,
) -> tuple[OutputType, float, int, int, dict]:
    """OpenAI-compatible query (chat completions, optional function calling). Same return shape as gemini.query."""
    if cfg is None:
        raise ValueError("cfg is required for OpenAI backend")
    filtered = {k: v for k, v in model_kwargs.items() if v is not None}
    model = filtered.get("model", "")
    stage = _stage_config_for_model(cfg, model)
    client = OpenAI(
        api_key=stage.api_key,
        base_url=stage.base_url or None,
        timeout=1200.0,
    )
    messages = _build_messages(system_message, user_message, model=model)
    if not messages:
        raise ValueError("Either system_message or user_message must be provided")

    # Function calling requires non_thinking mode for Qwen (errors on
    # tool_choice=required + thinking). Claude supports thinking + tool use
    # as long as tool_choice is auto/none — handled below by
    # _NO_TOOL_CHOICE_REQUIRED_PREFIXES, which keeps tool_choice=auto for Claude.
    is_claude = model.lower().startswith("claude")
    use_thinking = func_spec is None or is_claude
    profile = get_profile(model, use_thinking=use_thinking)

    extra_body: dict[str, Any] = {}
    if "top_k" in profile:
        extra_body["top_k"] = profile["top_k"]
    if "enable_thinking" in profile:
        extra_body["enable_thinking"] = profile["enable_thinking"]
    # Merge model-specific thinking params (synced from agentic-mle)
    if use_thinking:
        extra_body.update(get_thinking_extra_body(model))

    params: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": profile.get("temperature", filtered.get("temperature", 1.0)),
        "max_tokens": filtered.get("max_tokens", 16384),
    }
    if "top_p" in profile:
        params["top_p"] = profile["top_p"]
    if "presence_penalty" in profile:
        params["presence_penalty"] = profile["presence_penalty"]
    if extra_body:
        params["extra_body"] = extra_body
    deepseek_json_response = func_spec is not None and model.lower().startswith("deepseek")
    if deepseek_json_response:
        # DeepSeek cannot require a tool call. JSON mode keeps feedback
        # structured without relying on an optional tool invocation. Its
        # default thinking mode can otherwise consume the whole output budget.
        params["response_format"] = {"type": "json_object"}
        params["extra_body"] = {
            **params.get("extra_body", {}),
            "thinking": {"type": "disabled"},
        }
        params["messages"] = [*messages, {
            "role": "user",
            "content": (
                f"Return only a JSON object for {func_spec.name} matching this schema: "
                f"{json.dumps(func_spec.json_schema)}"
            ),
        }]
    elif func_spec is not None:
        tool_dict = func_spec.as_openai_tool_dict
        if not supports_json_schema(model):
            tool_dict.pop("strict", None)
        params["tools"] = [tool_dict]
        if supports_tool_choice_required(model):
            params["tool_choice"] = func_spec.openai_tool_choice_dict

    t0 = time.time()
    logger.info(f"Querying OpenAI-compatible API with model: {model}")
    try:
        completion = client.chat.completions.create(**params)
    except Exception as e:
        logger.error(f"Error calling OpenAI-compatible API: {e}")
        raise
    req_time = time.time() - t0
    choice = completion.choices[0]
    message = choice.message

    if getattr(choice, "finish_reason", None) == "length":
        logger.warning(f"Response truncated by max_tokens ({params.get('max_tokens')}), consider increasing it")
        if deepseek_json_response:
            raise ValueError("Structured DeepSeek response was truncated")

    if func_spec is None:
        output = message.content or ""
        logger.info(f"OpenAI response: {output}", extra={"verbose": True})
    elif deepseek_json_response:
        output = json.loads(message.content or "")
        jsonschema.validate(output, func_spec.json_schema)
        logger.info("DeepSeek structured response validated", extra={"verbose": True})
    else:
        if not message.tool_calls:
            raise ValueError("Expected function call, got no tool_calls")
        tc = message.tool_calls[0]
        if tc.function.name != func_spec.name:
            raise ValueError(f"Function name mismatch: expected {func_spec.name}, got {tc.function.name}")
        try:
            output = _parse_json_args(tc.function.arguments or "{}")
        except json.JSONDecodeError as e:
            logger.error(f"Invalid function arguments: {tc.function.arguments}")
            raise e
        logger.info(f"OpenAI function call response: {output}", extra={"verbose": True})

    in_tok = getattr(completion.usage, "prompt_tokens", 0) or 0
    out_tok = getattr(completion.usage, "completion_tokens", 0) or 0
    info = {
        "model": getattr(completion, "model", model),
        "created": getattr(completion, "created", int(time.time())),
    }
    return output, req_time, in_tok, out_tok, info


def _prompt_to_messages(prompt: str | dict | list, model: str = "") -> list[dict[str, str]]:
    """Convert prompt to chat messages. Supports Qwen/OpenAI chat format: {system, user, assistant}.

    For GPT models, assistant content is appended to the user message instead of
    being sent as a separate assistant message, because GPT models may return
    empty responses when they see a trailing assistant prefill.
    """
    if isinstance(prompt, dict) and ("system" in prompt or "user" in prompt or "assistant" in prompt):
        messages = []
        if prompt.get("system"):
            messages.append({"role": "system", "content": str(prompt["system"])})

        is_gpt = (model or "").lower().startswith("gpt")
        user_content = str(prompt["user"]) if prompt.get("user") else ""
        assistant_content = str(prompt["assistant"]) if prompt.get("assistant") else ""

        if is_gpt and assistant_content:
            # GPT: merge assistant prefill into user message
            combined = f"{user_content}\n\n{assistant_content}" if user_content else assistant_content
            messages.append({"role": "user", "content": combined})
        else:
            if user_content:
                messages.append({"role": "user", "content": user_content})
            if assistant_content:
                messages.append({"role": "assistant", "content": assistant_content})

        if not messages:
            raise ValueError("Chat dict must have at least one of: system, user, assistant")
        return messages
    content = prompt if isinstance(prompt, str) else compile_prompt_to_md(prompt)
    return [{"role": "user", "content": content}]


def generate(
    prompt: str | dict | list,
    cfg: Config,
    temperature: float | None = None,
    max_tokens: int | None = None,
    stop_tokens: list[str] | None = None,
    json_schema: dict | None = None,
    max_retries: int = 20,
    retry_delay: float = 3,
) -> str:
    """Streaming text generation via OpenAI-compatible Chat API. Supports chat format {system, user, assistant} for Qwen."""
    stage = cfg.agent.code
    model = stage.model
    messages = _prompt_to_messages(prompt, model=model)
    client = OpenAI(
        api_key=stage.api_key,
        base_url=stage.base_url or None,
        timeout=1200.0,
    )
    # Qwen: thinking + json_schema are mutually exclusive — drop schema, keep thinking.
    if json_schema is not None and thinking_json_incompatible(model):
        json_schema = None
    # Claude: adaptive thinking + json_schema both supported — always keep thinking ON.
    # Other models: thinking on only when no json_schema (legacy Qwen-aligned behavior).
    is_claude = model.lower().startswith("claude")
    use_thinking = json_schema is None or is_claude
    profile = get_profile(model, use_thinking=use_thinking)

    extra_body: dict[str, Any] = {}
    if "top_k" in profile:
        extra_body["top_k"] = profile["top_k"]
    if "enable_thinking" in profile:
        extra_body["enable_thinking"] = profile["enable_thinking"]
    # Merge model-specific thinking params (synced from agentic-mle)
    if use_thinking:
        extra_body.update(get_thinking_extra_body(model))

    params: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": profile.get("temperature", temperature if temperature is not None else 1.0),
        "stream": True,
    }
    if max_tokens is not None:
        params["max_tokens"] = max_tokens
    elif not (model.lower().startswith("deepseek") and use_thinking):
        params["max_tokens"] = 16384
    if "top_p" in profile:
        params["top_p"] = profile["top_p"]
    if "presence_penalty" in profile:
        params["presence_penalty"] = profile["presence_penalty"]
    if extra_body:
        params["extra_body"] = extra_body
    if stop_tokens:
        params["stop"] = stop_tokens
    if json_schema is not None:
        if supports_json_schema(model):
            params["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "structured_output", "strict": False, "schema": json_schema},
            }
        else:
            params["response_format"] = {"type": "json_object"}

    logger.info(f"generate messages: {len(messages)} turns", extra={"verbose": True})
    for attempt in range(max_retries):
        attempt_start = time.perf_counter()
        try:
            stream = client.chat.completions.create(**params)
            full_text = ""
            finish_reason = None
            for chunk in stream:
                if chunk.choices:
                    choice = chunk.choices[0]
                    if choice.delta.content:
                        full_text += choice.delta.content
                    finish_reason = choice.finish_reason or finish_reason
            if "</think>" in full_text:
                full_text = full_text[full_text.find("</think>") + 8:]
            if finish_reason == "length":
                raise ValueError(
                    f"stream ended at max_tokens={params.get('max_tokens', 'provider default')}"
                )
            if not full_text.strip():
                raise ValueError(f"stream returned no final content (finish_reason={finish_reason})")
            logger.info(
                "LLM_TIMING kind=generate model=%s attempt=%d elapsed_seconds=%.3f input_chars=%d output_chars=%d",
                model,
                attempt + 1,
                time.perf_counter() - attempt_start,
                sum(len(str(message["content"])) for message in messages),
                len(full_text),
            )
            logger.info(f"generate response: {full_text}", extra={"verbose": True})
            return full_text
        except Exception as e:
            logger.warning(f"generate failed, retrying {attempt + 1}/{max_retries}: {e}")
            if attempt >= max_retries - 1:
                logger.error("generate retry limit reached")
                raise LLMRetryExhausted(
                    f"LLM generation failed after {max_retries} attempts"
                ) from e
            time.sleep(retry_delay)
    return ""
