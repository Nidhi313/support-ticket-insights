"""Rank themes by impact. Code decides the order, not the LLM."""
import pandas as pd

URGENCY = {"low": 1, "medium": 2, "high": 3}


def rank_clusters(df: pd.DataFrame) -> pd.DataFrame:
    """df has one row per issue with cluster_id and urgency columns."""
    d = df.assign(u=df["urgency"].map(URGENCY))
    out = d.groupby("cluster_id").agg(
        size=("u", "size"),
        avg_urgency=("u", "mean"),
        pct_high=("urgency", lambda s: round((s == "high").mean() * 100)),
    )
    out["score"] = out["size"] * out["avg_urgency"]
    return out.sort_values("score", ascending=False).reset_index()