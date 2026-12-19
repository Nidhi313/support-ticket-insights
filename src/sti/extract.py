"""Extract a TicketInsight from one ticket with an LLM (Groq via the openai SDK)."""

import time
from functools import cache
from pathlib import Path

from openai import OpenAI
from pydantic import ValidationError

from sti import config
from sti.schema import TicketInsight

PROMPTS_DIR = Path(__file__).resolve().parents[2] / "prompts"
RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {"name": "TicketInsight", "schema": TicketInsight.model_json_schema()},
}


@cache
def get_client() -> OpenAI:
    return OpenAI(base_url=config.LLM_BASE_URL, api_key=config.LLM_API_KEY)


def build_prompt(text: str, version: str) -> str:
    path = PROMPTS_DIR / f"extract_{version}.txt"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; check PROMPT_VERSION in .env")
    # str.replace, not .format: the prompt contains literal JSON braces.
    return path.read_text(encoding="utf-8").replace("{text}", text)


def extract_one(text: str, model: str) -> tuple[TicketInsight | None, dict]:
    """Return the parsed insight (or None after one failed retry) and a log dict.

    Pass config.CHEAP_MODEL or config.STRONG_MODEL as model.
    """
    if not model:
        raise ValueError("model is empty; set CHEAP_MODEL / STRONG_MODEL in .env")
    version = config.PROMPT_VERSION
    prompt = build_prompt(text, version)
    log = {"model": model, "prompt_version": version, "input_tokens": 0, "output_tokens": 0,
           "latency_ms": 0, "valid": False, "retried": False, "quote_found": False}
    insight = None

    for attempt in range(2):
        start = time.perf_counter()
        resp = get_client().chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            response_format=RESPONSE_FORMAT,
            temperature=0,
            reasoning_effort=config.REASONING_EFFORT,
        )
        log["latency_ms"] += round((time.perf_counter() - start) * 1000)
        if resp.usage:
            log["input_tokens"] += resp.usage.prompt_tokens
            log["output_tokens"] += resp.usage.completion_tokens
        try:
            insight = TicketInsight.model_validate_json(resp.choices[0].message.content or "")
            break
        except ValidationError as e:
            if attempt == 0:
                log["retried"] = True
                prompt += (
                    "\n\nYour previous answer failed validation with this error:\n"
                    f"{e}\nReturn corrected JSON only."
                )

    log["valid"] = insight is not None
    if insight is not None:
        quote = insight.quote.strip().lower()
        log["quote_found"] = bool(quote) and quote in text.lower()
    return insight, log
