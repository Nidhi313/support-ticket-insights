"""Evaluate extract_one against the hand-labelled gold set.

Usage: python -m sti.evaluate [--model NAME|cheap|strong] [--prompt VERSION]
Defaults: CHEAP_MODEL and PROMPT_VERSION from .env (v3 if unset); REASONING_EFFORT from .env.
"""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

from sti import config
from sti.extract import extract_one
from sti.make_gold import GOLD_FILE, LABELS_DIR, LABELS_FILE
from sti.run_batch import OUT_DIR, SLEEP_S, resolve_model

SCORED = ["area", "urgency", "mood"]


def evaluate(model: str, prompt: str) -> tuple[list[dict], dict, Path]:
    """Run the gold set; return per-issue records, summary metrics and the output path."""
    config.PROMPT_VERSION = prompt
    texts = pd.read_csv(LABELS_DIR / GOLD_FILE)[["number", "text"]]
    gold = pd.read_csv(LABELS_DIR / LABELS_FILE, keep_default_na=False)
    df = texts.merge(gold, on="number")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"eval_{datetime.now():%Y%m%d_%H%M%S}_{prompt}.jsonl"
    results = []
    with open(out_path, "w", encoding="utf-8") as f:
        for k, row in enumerate(df.itertuples()):
            if k:
                time.sleep(SLEEP_S)
            try:
                insight, log = extract_one(row.text, model)
            except Exception as e:  # API error: count as invalid and keep going
                insight = None
                log = {"model": model, "prompt_version": prompt, "input_tokens": 0,
                       "output_tokens": 0, "latency_ms": 0, "valid": False, "retried": False,
                       "quote_found": False, "error": f"{type(e).__name__}: {e}"}
            rec = {"number": int(row.number),
                   "gold": {c: getattr(row, c) for c in ["issue", *SCORED, "quote"]},
                   "pred": insight.model_dump() if insight else {}, "log": log}
            results.append(rec)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            status = "ok" if log["valid"] else log.get("error", "FAILED")[:80]
            print(f"  {k + 1}/{len(df)} #{row.number}: {status}")

    n = len(results)
    called = [r["log"] for r in results if "error" not in r["log"]]
    summary = {f"{f} accuracy": sum(r["pred"].get(f) == r["gold"][f] for r in results) / n
               for f in SCORED}
    summary["valid"] = sum(r["log"]["valid"] for r in results) / n
    summary["quote_found"] = sum(r["log"]["quote_found"] for r in results) / n
    summary["API errors"] = n - len(called)
    summary["avg output tokens"] = sum(c["output_tokens"] for c in called) / max(len(called), 1)
    summary["avg latency_ms"] = sum(c["latency_ms"] for c in called) / max(len(called), 1)
    return results, summary, out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="cheap", help="model name, or cheap/strong")
    parser.add_argument("--prompt", default=config.PROMPT_VERSION, help="e.g. v1, v3")
    args = parser.parse_args()
    model = resolve_model(args.model)

    results, summary, out_path = evaluate(model, args.prompt)
    print(f"\nmodel {model}, prompt {args.prompt}, reasoning_effort {config.REASONING_EFFORT}, "
          f"n={len(results)}")
    for key, value in summary.items():
        shown = f"{value:.0%}" if key in ("valid", "quote_found") or "accuracy" in key \
            else f"{value:.0f}"
        print(f"{key:18} {shown}")

    misses = [r for r in results if r["pred"].get("area") != r["gold"]["area"]]
    print(f"\nArea mismatches ({len(misses)}):")
    for r in misses:
        print(f"  #{r['number']}: gold {r['gold']['area']:15} model {r['pred'].get('area', '-')}")
    print(f"\nsaved: {out_path}")


if __name__ == "__main__":
    main()
