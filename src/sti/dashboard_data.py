"""Pure data functions for the dashboard: loading, filters, KPIs and aggregations.

No Streamlit here, so everything is unit-testable. Imports stay light (pandas only).
"""

import json
import re
from pathlib import Path

import pandas as pd

from sti.scoring import rank_clusters

ISSUE_URL = "https://github.com/supabase/supabase/issues/{}"
URGENCY_ORDER = ["low", "medium", "high"]
URGENCY_COLORS = {"low": "#9aa5b1", "medium": "#f0a030", "high": "#d64545"}
MOOD_ORDER = ["angry", "frustrated", "neutral", "positive"]
NEGATIVE_MOODS = {"angry", "frustrated"}
SCORED_FIELDS = ["area", "urgency", "mood"]
AREA_LABELS = {
    "auth": "Auth", "docs": "Docs", "platform": "Platform", "studio": "Studio",
    "self_hosted": "Self-hosted", "database": "Database", "edge_functions": "Edge Functions",
    "storage": "Storage", "other": "Other",
}


def area_label(area: str) -> str:
    """Display name for an area code (display only; data keeps the codes)."""
    return AREA_LABELS.get(area, str(area).replace("_", " ").capitalize())


def issue_url(number) -> str:
    return ISSUE_URL.format(int(number))


# --- loading ----------------------------------------------------------------

def merge_issues(insights: pd.DataFrame, clusters: pd.DataFrame, themes: list[dict]) -> pd.DataFrame:
    """Valid insights + cluster_id + theme name. Issues without a cluster get theme 'Unclustered'."""
    df = insights[insights["area"].astype(str).str.strip() != ""].copy()
    df = df.merge(clusters[["number", "cluster_id"]], on="number", how="left")
    df["cluster_id"] = df["cluster_id"].astype("Int64")
    names = {t["cluster_id"]: (t.get("name") or f"Cluster {t['cluster_id']}") for t in themes}
    df["theme"] = df["cluster_id"].map(lambda c: names.get(c, "Unclustered") if pd.notna(c) else "Unclustered")
    return df.reset_index(drop=True)


def load_app_data(app_data: Path) -> tuple[pd.DataFrame, list[dict], list[dict]]:
    """Return (issues, themes, evals) from app_data/."""
    themes = json.loads((app_data / "themes.json").read_text(encoding="utf-8"))
    insights = pd.read_csv(app_data / "insights.csv", keep_default_na=False)
    clusters = pd.read_csv(app_data / "clusters.csv")
    eval_path = app_data / "eval.json"
    evals = json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else []
    return merge_issues(insights, clusters, themes), themes, evals


def parse_eval_md(text: str) -> list[dict]:
    """Parse docs/eval_results.md (setup table + metric table) into one dict per setup."""
    setups, metrics = {}, {}
    for line in text.splitlines():
        cells = [c.strip().strip("`") for c in line.strip().strip("|").split("|")]
        if len(cells) == 3 and re.fullmatch(r"[A-Z]", cells[0]):
            prompt = re.search(r"extract_(\w+)\.txt", cells[2])
            setups[cells[0]] = {"setup": cells[0], "model": cells[1],
                                "prompt": prompt.group(1) if prompt else cells[2]}
        elif (len(cells) >= 2 and line.strip().startswith("|") and cells[0]
              and cells[0] not in ("Metric", "Setup") and not set(cells[0]) <= set("-:")):
            metrics[cells[0]] = cells[1:]
    out = []
    for i, key in enumerate(sorted(setups)):
        row = dict(setups[key])
        for name, values in metrics.items():
            v = values[i]
            num = float(re.match(r"[\d,.]+", v).group().replace(",", ""))
            row[name] = num / 100 if v.endswith("%") or "%" in v.split()[0] else num
        out.append(row)
    return out


def headline_eval(evals: list[dict]) -> dict:
    """The setup used for the insights (flag set by build_app_data), else the last one."""
    for e in evals:
        if e.get("used_for_insights"):
            return e
    return evals[-1] if evals else {}


# --- filters ----------------------------------------------------------------

def filter_issues(df: pd.DataFrame, area=None, urgency=None, mood=None, theme=None) -> pd.DataFrame:
    """Each argument is a list of allowed values; None or empty means 'all'."""
    mask = pd.Series(True, index=df.index)
    for col, allowed in [("area", area), ("urgency", urgency), ("mood", mood), ("theme", theme)]:
        if allowed:
            mask &= df[col].isin(allowed)
    return df[mask]


def search_issues(df: pd.DataFrame, query: str) -> pd.DataFrame:
    """Case-insensitive substring search over number, issue, quote and theme."""
    q = (query or "").strip().lower()
    if not q:
        return df
    hay = (df["number"].astype(str) + " " + df["issue"] + " " + df["quote"] + " " + df["theme"]).str.lower()
    return df[hay.str.contains(q, regex=False)]


# --- KPIs and aggregations ----------------------------------------------------

def kpis(df: pd.DataFrame) -> dict:
    n = len(df)
    clustered = df.loc[df["theme"] != "Unclustered", "theme"]
    return {
        "issues": n,
        "pct_high": round(100 * (df["urgency"] == "high").mean()) if n else 0,
        "pct_negative": round(100 * df["mood"].isin(NEGATIVE_MOODS).mean()) if n else 0,
        "themes": int(clustered.nunique()),
    }


def area_urgency_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Long table: area, urgency, count (areas sorted by total, descending)."""
    counts = df.groupby(["area", "urgency"]).size().rename("count").reset_index()
    order = df["area"].value_counts().index.tolist()
    counts["area"] = pd.Categorical(counts["area"], categories=order, ordered=True)
    counts["urgency"] = pd.Categorical(counts["urgency"], categories=URGENCY_ORDER, ordered=True)
    return counts.sort_values(["area", "urgency"]).reset_index(drop=True)


def negative_mood_by_area(df: pd.DataFrame) -> pd.DataFrame:
    """Per area: issues, negative (angry + frustrated) and pct_negative; most negative first."""
    out = (df.assign(negative=df["mood"].isin(NEGATIVE_MOODS))
             .groupby("area").agg(issues=("negative", "size"), negative=("negative", "sum"))
             .reset_index())
    out["negative"] = out["negative"].astype(int)
    out["pct_negative"] = (100 * out["negative"] / out["issues"]).round().astype(int)
    return out.sort_values(["pct_negative", "negative", "area"],
                           ascending=[False, False, True]).reset_index(drop=True)


def most_frustrated_area(df: pd.DataFrame) -> dict | None:
    """Area with the highest % negative mood (ties: more negative issues). None if no negatives."""
    table = negative_mood_by_area(df)
    if table.empty or table["negative"].iloc[0] == 0:
        return None
    return table.iloc[0].to_dict()


def top_theme(df: pd.DataFrame, themes: list[dict]) -> str | None:
    table = theme_table(df, themes)
    return None if table.empty else table.iloc[0]["name"]


def theme_table(df: pd.DataFrame, themes: list[dict]) -> pd.DataFrame:
    """Rank the themes present in df with rank_clusters; add name, top area, fix and examples."""
    clustered = df[df["cluster_id"].notna()]
    cols = ["rank", "cluster_id", "name", "size", "pct_high", "top_area", "score",
            "suggested_fix", "summary", "example_1", "example_2", "example_3"]
    if clustered.empty:
        return pd.DataFrame(columns=cols)
    ranked = rank_clusters(clustered.assign(cluster_id=clustered["cluster_id"].astype(int)))
    by_id = {t["cluster_id"]: t for t in themes}
    top_area = clustered.groupby("cluster_id")["area"].agg(lambda s: s.value_counts().index[0])
    rows = []
    for i, r in enumerate(ranked.itertuples(), 1):
        t = by_id.get(r.cluster_id, {})
        ex = (t.get("example_numbers") or []) + [None] * 3
        rows.append({
            "rank": i, "cluster_id": r.cluster_id,
            "name": t.get("name") or f"Cluster {r.cluster_id}",
            "size": int(r.size), "pct_high": int(r.pct_high),
            "top_area": top_area[r.cluster_id], "score": round(float(r.score), 1),
            "suggested_fix": t.get("suggested_fix") or "", "summary": t.get("summary") or "",
            **{f"example_{j + 1}": issue_url(n) if n else None for j, n in enumerate(ex[:3])},
        })
    return pd.DataFrame(rows, columns=cols)


def eval_table(evals: list[dict]) -> pd.DataFrame:
    rows = [{"model": e["model"].split("/")[-1], "prompt": e["prompt"],
             **{f"{f} accuracy": e.get(f"{f} accuracy") for f in SCORED_FIELDS},
             "valid JSON": e.get("valid"), "quote found": e.get("quote_found"),
             "avg output tokens": e.get("avg output tokens"),
             "avg latency (ms)": e.get("avg latency (ms)")} for e in evals]
    return pd.DataFrame(rows)


def eval_accuracy_long(evals: list[dict]) -> pd.DataFrame:
    """Long table for a grouped bar: label, field, accuracy."""
    rows = [{"label": f"{e['prompt']} · {e['model'].split('-')[-1]}", "field": f,
             "accuracy": e.get(f"{f} accuracy")} for e in evals for f in SCORED_FIELDS]
    return pd.DataFrame(rows, columns=["label", "field", "accuracy"])


def issues_for_export(df: pd.DataFrame) -> pd.DataFrame:
    cols = ["number", "area", "urgency", "mood", "theme", "issue", "quote"]
    return df[cols].reset_index(drop=True)
