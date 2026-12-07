"""Load the Bitext customer support dataset and split it into benchmark and train sets."""

from pathlib import Path

import pandas as pd

DATASET_NAME = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
BENCH_FILE = "bitext_bench.csv"
TRAIN_FILE = "bitext_train.csv"


def fetch_bitext() -> pd.DataFrame:
    """Download the train split; return text, category and intent columns."""
    from datasets import load_dataset

    ds = load_dataset(DATASET_NAME, split="train")
    df = ds.to_pandas()[["instruction", "category", "intent"]]
    return df.rename(columns={"instruction": "text"})


def split_bitext(
    df: pd.DataFrame, n_per_category: int = 50, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clean the rows, then take n_per_category rows per category as the benchmark set."""
    df = df[["text", "category", "intent"]].copy()
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"] != ""]
    df = df.drop_duplicates(subset="text").reset_index(drop=True)

    shuffled = df.sample(frac=1, random_state=seed)
    bench_idx = shuffled.groupby("category").head(n_per_category).index

    bench = df.loc[bench_idx].sort_values("category", kind="stable")
    bench = bench.reset_index(drop=True)
    bench.insert(0, "ticket_id", [f"B{i:04d}" for i in range(1, len(bench) + 1)])

    train = df.drop(index=bench_idx).reset_index(drop=True)
    return bench, train


def load_bitext(
    n_per_category: int = 50, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the benchmark and train sets and save them to data/raw/."""
    bench, train = split_bitext(fetch_bitext(), n_per_category, seed)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    bench.to_csv(RAW_DIR / BENCH_FILE, index=False)
    train.to_csv(RAW_DIR / TRAIN_FILE, index=False)
    return bench, train


def main() -> None:
    bench, train = load_bitext()
    print(f"Benchmark set: {len(bench)} rows -> {RAW_DIR / BENCH_FILE}")
    print(f"Train set:     {len(train)} rows -> {RAW_DIR / TRAIN_FILE}")
    counts = pd.DataFrame(
        {
            "bench": bench["category"].value_counts(),
            "train": train["category"].value_counts(),
        }
    ).fillna(0).astype(int).sort_index()
    print("\nRows per category:")
    print(counts.to_string())


if __name__ == "__main__":
    main()
