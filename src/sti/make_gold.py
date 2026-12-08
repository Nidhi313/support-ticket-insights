"""Sample issues for hand-labelling into a gold set."""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ISSUES_CSV = ROOT / "data" / "raw" / "issues_supabase.csv"
LABELS_DIR = ROOT / "data" / "labels"
GOLD_FILE = "gold_50.csv"
LABELS_FILE = "gold_50_labels.csv"
LABEL_COLUMNS = ["issue", "area", "urgency", "mood", "quote"]


def make_gold(n: int = 50, seed: int = 7, force: bool = False) -> pd.DataFrame:
    """Write gold_50.csv (number, text, empty labels) and gold_50_labels.csv (number, labels)."""
    labels_path = LABELS_DIR / LABELS_FILE
    if labels_path.exists() and not force:
        raise FileExistsError(
            f"{labels_path} already exists and may hold your labels; use --force to overwrite."
        )
    issues = pd.read_csv(ISSUES_CSV)
    gold = issues.sample(n=n, random_state=seed)[["number", "text"]]
    gold = gold.sort_values("number").reset_index(drop=True)
    for col in LABEL_COLUMNS:
        gold[col] = ""

    LABELS_DIR.mkdir(parents=True, exist_ok=True)
    gold.to_csv(LABELS_DIR / GOLD_FILE, index=False)
    gold[["number", *LABEL_COLUMNS]].to_csv(labels_path, index=False)
    return gold


def main() -> None:
    try:
        gold = make_gold(force="--force" in sys.argv[1:])
    except FileExistsError as e:
        sys.exit(str(e))
    print(f"{len(gold)} issues -> {LABELS_DIR / GOLD_FILE}")
    print(f"Label template -> {LABELS_DIR / LABELS_FILE}")


if __name__ == "__main__":
    main()
