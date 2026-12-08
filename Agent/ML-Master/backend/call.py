import logging

from utils.llm_caller import LLM
from backend.backend_utils import PromptType, compile_prompt_to_md
from utils.config_mcts import Config
from localml_scheduler.adapters.agy_cli import run_agy
from localml_scheduler.adapters.codex_cli import run_codex

logger = logging.getLogger("ml-master")

_CLI_BACKENDS = {
    "gpt-6-luna": run_codex,
    "gemini-4-hydrogen-medium": run_agy,
}


def _call_cli_backend(prompt: PromptType | None, cfg: Config) -> str | None:
    model = cfg.agent.code.model
    runner = _CLI_BACKENDS.get(model)
    if runner is None:
        return None
    if isinstance(prompt, str):
        body = prompt
    elif isinstance(prompt, list):
        body = "\n\n".join(
            f"{message['role'].upper()}:\n{message['content']}" for message in prompt
        )
    else:
        body = compile_prompt_to_md(prompt)
    cli_prompt = (
        f"Use only the supplied prompt; do not inspect files or call tools.\n\n{body}"
        if model == "gemini-4-hydrogen-medium"
        else body
    )
    return runner(cli_prompt, cwd=cfg.workspace_dir).text

def r1_query(
    prompt: PromptType | None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    cfg:Config=None,
    **model_kwargs,
):
    cli_response = _call_cli_backend(prompt, cfg)
    if cli_response is not None:
        return cli_response
    llm = LLM(
        base_url=cfg.agent.code.base_url,
        api_key=cfg.agent.code.api_key,
        model_name=cfg.agent.code.model
    )
    logger.info(f"using {llm.model_name} to generate code.")
    logger.info("---Querying model---", extra={"verbose": True})
    if type(prompt) == str:
        logger.info(f"prompt: {prompt}", extra={"verbose": True})
    else:
        logger.info(f"prompt: {prompt[0]['content']}\n{prompt[1]['content']}", extra={"verbose": True})
    model_kwargs = model_kwargs | {
        "temperature": temperature,
        "max_tokens": max_tokens
    }
    if cfg.agent.steerable_reasoning == True:
        response = llm.stream_complete(
            prompt,
            **model_kwargs
        )
        
    else:
        response = llm.stream_generate(
            prompt,
            **model_kwargs
        )


    if "</think>" in response:
        res = response[response.find("</think>")+8:]
    else:
        res = response

    logger.info(f"response:\n{response}", extra={"verbose": True})
    logger.info(f"response without think:\n{res}", extra={"verbose": True})
    logger.info(f"---Query complete---", extra={"verbose": True})
    return res

def gpt_query(
    prompt: PromptType | None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    cfg:Config=None,
    **model_kwargs,
):
    cli_response = _call_cli_backend(prompt, cfg)
    if cli_response is not None:
        return cli_response
    llm = LLM(
        base_url=cfg.agent.code.base_url,
        api_key=cfg.agent.code.api_key,
        model_name=cfg.agent.code.model
    )
    logger.info(f"using {llm.model_name} to generate code.")
    logger.info("---Querying model---", extra={"verbose": True})
    if type(prompt) == str:
        logger.info(f"prompt: {prompt}", extra={"verbose": True})
    else:
        logger.info(f"prompt: {prompt[0]['content']}\n{prompt[1]['content']}", extra={"verbose": True})
    model_kwargs = model_kwargs | {
        "temperature": temperature,
        "max_tokens": max_tokens
    }

    response = llm.stream_generate(
        prompt,
        **model_kwargs
    )

    res = response
    logger.info(f"response:\n{response}", extra={"verbose": True})
    logger.info(f"---Query complete---", extra={"verbose": True})
    return res
