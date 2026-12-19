"""Copy dashboard inputs into app_data/ (committed; no raw issue text).

Usage: python -m sti.build_app_data   (or: make app-data)
"""

import json
import shutil
from pathlib import Path

from sti.dashboard_data import parse_eval_md

ROOT = Path(__file__).resolve().parents[2]
OUT, APP_DATA = ROOT / "data" / "out", ROOT / "app_data"


def main() -> None:
    APP_DATA.mkdir(exist_ok=True)
    for name in ("themes.json", "insights.csv", "clusters.csv"):
        shutil.copy2(OUT / name, APP_DATA / name)

    evals = parse_eval_md((ROOT / "docs" / "eval_results.md").read_text(encoding="utf-8"))
    calls = OUT / "calls.jsonl"
    if calls.exists():  # flag the setup that produced insights.csv
        first = json.loads(calls.read_text(encoding="utf-8").splitlines()[0])
        for e in evals:
            e["used_for_insights"] = (e["model"], e["prompt"]) == (first["model"], first["prompt_version"])
    (APP_DATA / "eval.json").write_text(json.dumps(evals, indent=2), encoding="utf-8")
    print(f"app_data/: themes.json, insights.csv, clusters.csv, eval.json ({len(evals)} setups)")


if __name__ == "__main__":
    main()
