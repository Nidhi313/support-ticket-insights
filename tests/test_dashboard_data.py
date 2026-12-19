import pandas as pd
import pytest

from sti import dashboard_data as dd

THEMES = [
    {"cluster_id": 0, "name": "Login breaks", "suggested_fix": "Fix login.", "summary": "s",
     "example_numbers": [1, 2, 3]},
    {"cluster_id": 1, "name": "Docs typos", "suggested_fix": "Lint docs.", "summary": "s",
     "example_numbers": [4, 5, 6]},
]


@pytest.fixture
def issues():
    insights = pd.DataFrame({
        "number":  [1, 2, 3, 4, 5, 6, 7],
        "issue":   ["OAuth loop", "Login fails", "JWT error", "Typo in guide", "Broken example",
                    "Wrong link", "Extraction failed"],
        "area":    ["auth", "auth", "auth", "docs", "docs", "docs", ""],  # row 7 failed
        "urgency": ["high", "high", "medium", "low", "low", "medium", ""],
        "mood":    ["angry", "frustrated", "neutral", "neutral", "positive", "neutral", ""],
        "quote":   ["q1", "q2", "q3", "q4", "q5", "q6", ""],
    })
    clusters = pd.DataFrame({"number": [1, 2, 3, 4, 5], "cluster_id": [0, 0, 0, 1, 1]})  # 6 unclustered
    return dd.merge_issues(insights, clusters, THEMES)


def test_merge_drops_failed_and_names_themes(issues):
    assert list(issues["number"]) == [1, 2, 3, 4, 5, 6]
    assert issues.set_index("number")["theme"].to_dict() == {
        1: "Login breaks", 2: "Login breaks", 3: "Login breaks",
        4: "Docs typos", 5: "Docs typos", 6: "Unclustered"}


def test_kpis(issues):
    assert dd.kpis(issues) == {"issues": 6, "pct_high": 33, "pct_negative": 33, "themes": 2}


def test_kpis_on_empty(issues):
    assert dd.kpis(issues.iloc[0:0]) == {"issues": 0, "pct_high": 0, "pct_negative": 0, "themes": 0}


def test_filters_combine_and_empty_means_all(issues):
    assert len(dd.filter_issues(issues)) == 6
    assert len(dd.filter_issues(issues, area=[], urgency=None)) == 6
    out = dd.filter_issues(issues, area=["auth"], urgency=["high", "medium"])
    assert list(out["number"]) == [1, 2, 3]
    assert list(dd.filter_issues(issues, area=["auth"], mood=["angry"])["number"]) == [1]
    assert list(dd.filter_issues(issues, theme=["Docs typos"])["number"]) == [4, 5]
    assert dd.filter_issues(issues, area=["docs"], urgency=["high"]).empty


def test_search(issues):
    assert list(dd.search_issues(issues, "LOGIN")["number"]) == [1, 2, 3]  # theme name matches too
    assert list(dd.search_issues(issues, "5")["number"]) == [5]
    assert len(dd.search_issues(issues, "  ")) == 6


def test_area_urgency_counts(issues):
    c = dd.area_urgency_counts(issues)
    got = {(r.area, r.urgency): r.count for r in c.itertuples()}
    assert got == {("auth", "high"): 2, ("auth", "medium"): 1,
                   ("docs", "low"): 2, ("docs", "medium"): 1}
    assert c["count"].sum() == len(issues)


def test_negative_mood_by_area_sorted(issues):
    t = dd.negative_mood_by_area(issues)
    assert t.to_dict("records") == [
        {"area": "auth", "issues": 3, "negative": 2, "pct_negative": 67},  # angry + frustrated
        {"area": "docs", "issues": 3, "negative": 0, "pct_negative": 0},
    ]


def test_most_frustrated_area(issues):
    assert dd.most_frustrated_area(issues)["area"] == "auth"
    assert dd.most_frustrated_area(dd.filter_issues(issues, area=["docs"])) is None  # no negatives
    assert dd.most_frustrated_area(issues.iloc[0:0]) is None


def test_top_theme(issues):
    assert dd.top_theme(issues, THEMES) == "Login breaks"
    assert dd.top_theme(dd.filter_issues(issues, urgency=["low"]), THEMES) == "Docs typos"
    assert dd.top_theme(issues.iloc[0:0], THEMES) is None


def test_theme_table_ranks_and_respects_filters(issues):
    t = dd.theme_table(issues, THEMES)
    assert list(t["name"]) == ["Login breaks", "Docs typos"]  # 3 x 2.33 = 7 beats 2 x 1 = 2
    assert list(t["size"]) == [3, 2] and list(t["pct_high"]) == [67, 0]
    assert list(t["top_area"]) == ["auth", "docs"]
    assert t.iloc[0]["example_1"] == "https://github.com/supabase/supabase/issues/1"

    filtered = dd.theme_table(dd.filter_issues(issues, urgency=["low"]), THEMES)
    assert list(filtered["name"]) == ["Docs typos"] and list(filtered["rank"]) == [1]
    assert dd.theme_table(issues.iloc[0:0], THEMES).empty


EVAL_MD = """
| Setup | Model | Prompt |
|---|---|---|
| A | `openai/gpt-oss-20b` | `prompts/extract_v1.txt` |
| C | `openai/gpt-oss-120b` | `prompts/extract_v3.txt` |

| Metric | A) v1 + CHEAP | C) v3 + STRONG |
|---|---:|---:|
| area accuracy | 72% (36/50) | 88% (44/50) |
| urgency accuracy | 64% (32/50) | 74% (37/50) |
| mood accuracy | 56% (28/50) | 86% (43/50) |
| valid | 100% | 100% |
| avg latency (ms) | 2,933 | 1,795 |
"""


def test_parse_eval_md_and_long_table():
    evals = dd.parse_eval_md(EVAL_MD)
    assert [(e["setup"], e["model"], e["prompt"]) for e in evals] == [
        ("A", "openai/gpt-oss-20b", "v1"), ("C", "openai/gpt-oss-120b", "v3")]
    assert evals[1]["area accuracy"] == pytest.approx(0.88)
    assert evals[0]["valid"] == 1.0 and evals[0]["avg latency (ms)"] == 2933
    long = dd.eval_accuracy_long(evals)
    assert len(long) == 6 and set(long["label"]) == {"v1 · 20b", "v3 · 120b"}
    assert dd.headline_eval(evals)["setup"] == "C"
    evals[0]["used_for_insights"] = True
    assert dd.headline_eval(evals)["setup"] == "A"


def test_area_label():
    assert dd.area_label("self_hosted") == "Self-hosted"
    assert dd.area_label("edge_functions") == "Edge Functions"
    assert dd.area_label("new_area") == "New area"  # unknown codes still readable
