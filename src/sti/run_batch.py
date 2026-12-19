"""Run extract_one over a CSV of issues and save insights plus per-call logs.

Usage: python -m sti.run_batch [--input PATH] [--limit N] [--model NAME|cheap|strong] [--prompt VERSION]
Defaults: CHEAP_MODEL and PROMPT_VERSION from .env (v3 if unset); REASONING_EFFORT from .env.
Stops early on a rate limit; rows finished so far stay saved.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import pandas as pd
from openai import RateLimitError

from sti import config
from sti.extract import extract_one

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "data" / "raw" / "issues_supabase.csv"
OUT_DIR = ROOT / "data" / "out"
FIELDS = ["issue", "area", "urgency", "mood", "quote"]
SLEEP_S = 2


def resolve_model(name: str) -> str:
    """Accept 'cheap' / 'strong' as aliases for the models in .env."""
    return {"cheap": config.CHEAP_MODEL, "strong": config.STRONG_MODEL}.get(name, name)


def error_log(model: str, e: Exception) -> dict:
    return {"model": model, "prompt_version": config.PROMPT_VERSION, "input_tokens": 0,
            "output_tokens": 0, "latency_ms": 0, "valid": False, "retried": False,
            "quote_found": False, "error": f"{type(e).__name__}: {e}"}


def run_batch(input_path: Path, model: str, prompt: str,
              limit: int | None = None) -> tuple[list[dict], str | None]:
    """Return the per-call logs and, if the run stopped on a rate limit, the error text."""
    config.PROMPT_VERSION = prompt
    issues = pd.read_csv(input_path)
    if limit is not None:
        issues = issues.head(limit)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    logs, stopped = [], None
    # Write each row as it completes, so an interrupted run keeps its results.
    with open(OUT_DIR / "insights.csv", "w", newline="", encoding="utf-8") as f_csv, \
            open(OUT_DIR / "calls.jsonl", "w", encoding="utf-8") as f_log:
        writer = csv.DictWriter(f_csv, fieldnames=["number", *FIELDS])
        writer.writeheader()
        for k, row in enumerate(issues.itertuples()):
            if k:
                time.sleep(SLEEP_S)
            try:
                insight, log = extract_one(row.text, model)
            except RateLimitError as e:  # the SDK already retried; stop here
                stopped = f"#{row.number}: {e}"
                break
            except Exception as e:  # other API error: record it and keep going
                insight, log = None, error_log(model, e)
            log = {"number": int(row.number), **log}
            logs.append(log)
            fields = insight.model_dump() if insight else dict.fromkeys(FIELDS, "")
            writer.writerow({"number": int(row.number), **fields})
            f_log.write(json.dumps(log) + "\n")
            f_csv.flush()
            f_log.flush()
            print(f"  {k + 1}/{len(issues)} #{row.number}: {'ok' if log['valid'] else 'FAILED'}",
                  flush=True)
    return logs, stopped


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--model", default="cheap", help="model name, or cheap/strong")
    parser.add_argument("--prompt", default=config.PROMPT_VERSION, help="e.g. v1, v3")
    args = parser.parse_args()
    model = resolve_model(args.model)

    logs, stopped = run_batch(args.input, model, args.prompt, args.limit)
    n = len(logs)
    valid = sum(log["valid"] for log in logs)
    errors = sum("error" in log for log in logs)
    tokens_in = sum(log["input_tokens"] for log in logs)
    tokens_out = sum(log["output_tokens"] for log in logs)
    avg_ms = sum(log["latency_ms"] for log in logs) / n if n else 0
    if stopped:
        print(f"\nSTOPPED on Groq rate limit at {stopped[:300]}")
        print(f"Succeeded before the limit: {valid} valid of {n} processed (saved).")
    print(f"\nmodel {model}, prompt {args.prompt}, reasoning_effort {config.REASONING_EFFORT}")
    print(f"valid:        {valid}/{n} ({valid / n:.0%})" if n else "no rows")
    if errors:
        print(f"API errors:   {errors}")
    print(f"tokens:       {tokens_in + tokens_out} ({tokens_in} in, {tokens_out} out)")
    print(f"avg latency:  {avg_ms:.0f} ms")
    print(f"saved:        {OUT_DIR / 'insights.csv'}, {OUT_DIR / 'calls.jsonl'}")


if __name__ == "__main__":
    main()
