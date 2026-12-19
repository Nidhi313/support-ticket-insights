"""Name each cluster with an LLM, then rank clusters by impact (code decides the order).

Usage: python -m sti.themes [--model cheap|strong|NAME]   (default: strong)
Reads data/out/insights.csv, clusters.csv and emb.npy; writes data/out/themes.json.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, ValidationError, ValidationInfo, field_validator

from sti import config
from sti.cluster import embed, load_issues
from sti.extract import get_client
from sti.run_batch import OUT_DIR, SLEEP_S, resolve_model
from sti.scoring import rank_clusters

PROMPT_FILE = Path(__file__).resolve().parents[2] / "prompts" / "theme_v1.txt"
N_CLOSEST = 10


class Theme(BaseModel):
    name: str
    summary: str
    suggested_fix: str
    example_numbers: list[int] = Field(min_length=3, max_length=3)

    @field_validator("name")
    @classmethod
    def name_max_5_words(cls, v: str) -> str:
        if len(v.split()) > 5:
            raise ValueError("name must be at most 5 words")
        return v

    @field_validator("example_numbers")
    @classmethod
    def examples_in_cluster(cls, v: list[int], info: ValidationInfo) -> list[int]:
        allowed = (info.context or {}).get("allowed")
        if allowed is not None:
            outside = [n for n in v if n not in allowed]
            if outside:
                raise ValueError(f"example_numbers {outside} are not in this cluster")
        return v


RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {"name": "Theme", "schema": Theme.model_json_schema()},
}


def closest_to_centre(emb: np.ndarray, n: int = N_CLOSEST) -> np.ndarray:
    """Row indices of the n embeddings nearest (cosine) to their mean."""
    centre = emb.mean(axis=0)
    centre /= np.linalg.norm(centre)
    return np.argsort(-(emb @ centre))[:n]


def build_prompt(rows: pd.DataFrame) -> str:
    lines = "\n".join(f"{r.number} | {r.area} | {r.urgency} | {r.issue}" for r in rows.itertuples())
    return PROMPT_FILE.read_text(encoding="utf-8").replace("{issues}", lines)


def name_cluster(prompt: str, allowed: set[int], model: str) -> tuple[Theme | None, dict]:
    """Ask the model for a Theme; retry once with the validation error."""
    log = {"model": model, "input_tokens": 0, "output_tokens": 0, "latency_ms": 0,
           "valid": False, "retried": False}
    theme = None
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
            theme = Theme.model_validate_json(resp.choices[0].message.content or "",
                                              context={"allowed": allowed})
            break
        except ValidationError as e:
            if attempt == 0:
                log["retried"] = True
                prompt += (f"\n\nYour previous answer failed validation with this error:\n{e}\n"
                           "Return corrected JSON only.")
    log["valid"] = theme is not None
    return theme, log


def build_themes(model: str, out_dir: Path = OUT_DIR) -> list[dict]:
    insights = pd.read_csv(out_dir / "insights.csv", keep_default_na=False)
    issues = load_issues(out_dir / "insights.csv")  # same rows, same order as emb.npy
    emb = embed(issues["issue"].tolist(), out_dir=out_dir)
    clusters = pd.read_csv(out_dir / "clusters.csv")
    if not np.array_equal(clusters["number"].to_numpy(), issues["number"].to_numpy()):
        raise RuntimeError("clusters.csv is out of date; re-run python -m sti.cluster")

    df = clusters.merge(insights[["number", "area", "urgency", "issue"]], on="number")
    ranked = rank_clusters(df)
    themes = []
    for k, row in enumerate(ranked.itertuples()):
        if k:
            time.sleep(SLEEP_S)
        mask = (clusters["cluster_id"] == row.cluster_id).to_numpy()
        members = df[mask].reset_index(drop=True)
        top = members.iloc[closest_to_centre(emb[mask])]
        theme, log = name_cluster(build_prompt(top), set(members["number"]), model)
        themes.append({
            "rank": k + 1, "cluster_id": int(row.cluster_id), "size": int(row.size),
            "avg_urgency": round(float(row.avg_urgency), 2), "pct_high": int(row.pct_high),
            "score": round(float(row.score), 1),
            **(theme.model_dump() if theme else dict.fromkeys(Theme.model_fields)),
            "closest_numbers": top["number"].tolist(), "log": log,
        })
        print(f"  cluster {row.cluster_id}: {theme.name if theme else 'FAILED'}", flush=True)
    (out_dir / "themes.json").write_text(json.dumps(themes, indent=2), encoding="utf-8")
    return themes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="strong", help="cheap, strong, or a model name")
    args = parser.parse_args()
    model = resolve_model(args.model)

    themes = build_themes(model)
    print(f"\nmodel {model}; saved {OUT_DIR / 'themes.json'}\n\nTop 3 themes:")
    for t in themes[:3]:
        print(f"{t['rank']}. {t['name'] or '(naming failed)'}  "
              f"(size {t['size']}, {t['pct_high']}% high urgency, score {t['score']})")
        print(f"   fix: {t['suggested_fix'] or '-'}")


if __name__ == "__main__":
    main()
