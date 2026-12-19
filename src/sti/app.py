"""Streamlit product-insights dashboard for Supabase GitHub issues.

Run: streamlit run src/sti/app.py   (reads app_data/; build it with `make app-data`)
Drawing only: data logic lives in sti.dashboard_data. No LLM calls except "Try a ticket".
"""

import math
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from sti import config
from sti import dashboard_data as dd

APP_DATA = Path(__file__).resolve().parents[2] / "app_data"
MAX_TICKET_CHARS = 2000
MAX_TRIES = 5  # per browser session
URGENCY_SCALE = alt.Scale(domain=dd.URGENCY_ORDER, range=[dd.URGENCY_COLORS[u] for u in dd.URGENCY_ORDER])
MOOD_COLOR = "#7b5ea7"  # purple: red is reserved for high urgency
THEME_COLOR = "#3b6ea8"
EVAL_BLUES = ["#9ecae1", "#4292c6", "#08306b"]
LINK = st.column_config.LinkColumn(display_text=r"https://github\.com/.*/issues/(\d+)")


@st.cache_data
def load():
    return dd.load_app_data(APP_DATA)


def empty_note(df: pd.DataFrame) -> bool:
    if df.empty:
        st.info("No issues match the current filters.")
        return True
    return False


def with_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Add a display column for area codes."""
    return df.assign(area_label=df["area"].astype(str).map(dd.area_label))


# --- sidebar ----------------------------------------------------------------

def sidebar_filters(issues: pd.DataFrame) -> dict:
    st.sidebar.header("Filters")
    st.sidebar.caption("Empty = all. Every tab uses these filters.")
    opts = {
        "area": sorted(issues["area"].unique(), key=dd.area_label),
        "urgency": [u for u in dd.URGENCY_ORDER if u in set(issues["urgency"])],
        "mood": [m for m in dd.MOOD_ORDER if m in set(issues["mood"])],
        "theme": sorted(issues["theme"].unique()),
    }
    fmt = {"area": dd.area_label, "urgency": str.capitalize, "mood": str.capitalize}
    return {k: st.sidebar.multiselect(k.capitalize(), v, format_func=fmt.get(k, str))
            for k, v in opts.items()}


# --- tabs -------------------------------------------------------------------

def overview(df: pd.DataFrame, themes: list[dict]) -> None:
    k = dd.kpis(df)
    worst = dd.most_frustrated_area(df)
    row1, row2 = st.columns(3), st.columns(3)
    row1[0].metric("Issues analysed", k["issues"])
    row1[1].metric("High urgency", f"{k['pct_high']}%")
    row1[2].metric("Negative mood", f"{k['pct_negative']}%", help="Angry or frustrated")
    row2[0].metric("Themes found", k["themes"])
    row2[1].metric("Most frustrated area", dd.area_label(worst["area"]) if worst else "—",
                   help=(f"{worst['pct_negative']}% negative ({worst['negative']} of {worst['issues']} "
                         "issues are angry or frustrated)") if worst else "No negative-mood issues")
    st.markdown(f"**Top theme:** {dd.top_theme(df, themes) or '—'}",
                help="Highest ranked theme (size × average urgency) for the filtered issues")
    if empty_note(df):
        return

    left, right = st.columns(2)
    with left:
        st.markdown("##### Issues per area, by urgency")
        counts = with_labels(dd.area_urgency_counts(df))
        order = [dd.area_label(a) for a in df["area"].value_counts().index]
        bars = alt.Chart(counts).mark_bar().encode(
            x=alt.X("count:Q", title="Issues"),
            y=alt.Y("area_label:N", sort=order, title=None),
            color=alt.Color("urgency:N", scale=URGENCY_SCALE, sort=dd.URGENCY_ORDER, title="Urgency"),
            order=alt.Order("urgency_rank:Q"),
            tooltip=[alt.Tooltip("area_label:N", title="Area"), alt.Tooltip("urgency:N", title="Urgency"),
                     alt.Tooltip("count:Q", title="Issues")],
        ).transform_calculate(
            urgency_rank="indexof(['low','medium','high'], datum.urgency)"
        ).properties(height=320)
        st.altair_chart(bars, width="stretch")
        st.caption("How many issues each product area gets, split by the model's urgency label.")
    with right:
        st.markdown("##### Negative mood by area")
        neg = with_labels(dd.negative_mood_by_area(df))
        x_max = max(10, math.ceil(neg["pct_negative"].max() / 10) * 10)
        chart = alt.Chart(neg).mark_bar(color=MOOD_COLOR).encode(
            x=alt.X("pct_negative:Q", title="% angry or frustrated", scale=alt.Scale(domain=[0, x_max])),
            y=alt.Y("area_label:N", sort=neg["area_label"].tolist(), title=None),
            tooltip=[alt.Tooltip("area_label:N", title="Area"),
                     alt.Tooltip("pct_negative:Q", title="% negative"),
                     alt.Tooltip("negative:Q", title="Negative issues"),
                     alt.Tooltip("issues:Q", title="All issues")],
        ).properties(height=320)
        st.altair_chart(chart, width="stretch")
        st.caption("Most GitHub issues are written neutrally; this shows where frustration concentrates.")

    st.markdown("##### Top 3 themes")
    table = dd.theme_table(df, themes)
    for col, t in zip(st.columns(3), table.head(3).itertuples()):
        with col, st.container(border=True):
            st.markdown(f"**#{t.rank} {t.name}**")
            a, b = st.columns(2)
            a.metric("Issues", t.size)
            b.metric("High urgency", f"{t.pct_high}%")
            st.markdown(f"**Fix:** {t.suggested_fix}")
    st.caption("Themes ranked by size × average urgency for the filtered issues.")


def themes_tab(df: pd.DataFrame, themes: list[dict]) -> None:
    table = dd.theme_table(df, themes)
    if empty_note(table):
        return
    table = table.assign(top_area=table["top_area"].map(dd.area_label))
    st.markdown("##### Priority matrix")
    if len(table) < 2:
        st.info("Only one theme matches these filters")
    else:
        priority_matrix(table)

    st.markdown("##### Ranked themes")
    show = table.rename(columns={
        "rank": "Rank", "name": "Theme", "size": "Issues", "pct_high": "% high",
        "top_area": "Top area", "score": "Score", "suggested_fix": "Suggested fix",
        "example_1": "Example 1", "example_2": "Example 2", "example_3": "Example 3"})
    st.dataframe(
        show[["Rank", "Theme", "Issues", "% high", "Top area", "Score", "Suggested fix",
              "Example 1", "Example 2", "Example 3"]],
        hide_index=True, width="stretch",
        column_config={
            **{f"Example {i}": LINK for i in (1, 2, 3)},
            "% high": st.column_config.NumberColumn(format="%d%%", help="Share of high-urgency issues"),
            "Score": st.column_config.NumberColumn(format="%.0f",
                                                   help="Issues × average urgency (low 1, medium 2, high 3)"),
        })
    st.caption("Examples were chosen by the LLM from each theme's issues; ranking is done in code.")


def priority_matrix(table: pd.DataFrame) -> None:
    base = alt.Chart(table).encode(
        x=alt.X("size:Q", title="Issues in theme", scale=alt.Scale(zero=False, padding=30)),
        y=alt.Y("pct_high:Q", title="% high urgency", scale=alt.Scale(domain=[0, 100])),
    )
    tooltip = [alt.Tooltip("rank:Q", title="Rank"), alt.Tooltip("name:N", title="Theme"),
               alt.Tooltip("size:Q", title="Issues"), alt.Tooltip("pct_high:Q", title="% high urgency"),
               alt.Tooltip("top_area:N", title="Top area"), alt.Tooltip("score:Q", title="Score")]
    bubbles = base.mark_circle(opacity=0.75, color=THEME_COLOR, stroke="white").encode(
        size=alt.Size("score:Q", scale=alt.Scale(range=[300, 2500]), legend=None),
        tooltip=tooltip,
    )
    labels = base.mark_text(color="white", fontWeight="bold", fontSize=12).encode(
        text=alt.Text("rank_label:N"), tooltip=tooltip,
    ).transform_calculate(rank_label="'#' + datum.rank")
    st.altair_chart((bubbles + labels).properties(height=420), width="stretch")
    st.caption("Each bubble is a theme, numbered by rank (names in the table below). "
               "Top right = big and urgent; bubble size is the ranking score.")


def explorer(df: pd.DataFrame) -> None:
    query = st.text_input("Search issues", placeholder="e.g. oauth, restore, 54807")
    found = dd.issues_for_export(dd.search_issues(df, query))
    if found.empty:
        st.info(f"No issues match '{query.strip()}'." if query.strip() else
                "No issues match the current filters.")
        return
    st.caption(f"{len(found)} of {len(df)} filtered issues. Click a number to open it on GitHub.")
    view = found.assign(number=found["number"].map(dd.issue_url),
                        area=found["area"].map(dd.area_label))
    view.columns = [c.capitalize() for c in view.columns]
    st.dataframe(view, hide_index=True, width="stretch", height=520,
                 column_config={"Number": LINK})
    st.download_button("Download CSV", found.to_csv(index=False).encode("utf-8"),
                       file_name="supabase_issue_insights.csv", mime="text/csv")


def model_quality(evals: list[dict]) -> None:
    if not evals:
        st.info("No eval results in app_data/eval.json.")
        return
    headline = dd.headline_eval(evals)
    used = f"{headline['prompt']} prompt · {headline['model'].split('/')[-1]}"
    a, b, _ = st.columns([1, 1, 2])
    a.metric("Area accuracy", f"{headline.get('area accuracy', 0):.0%}",
             help=f"Setup used for the dashboard data ({used}); not affected by filters")
    b.metric("Valid JSON", f"{headline.get('valid', 0):.0%}",
             help=f"Setup used for the dashboard data ({used}); not affected by filters")
    st.markdown("##### Extraction accuracy on 50 hand-labelled issues")
    fmt = {c: st.column_config.NumberColumn(format="percent")
           for c in ["area accuracy", "urgency accuracy", "mood accuracy", "valid JSON", "quote found"]}
    fmt["avg output tokens"] = st.column_config.NumberColumn(format="%d")
    fmt["avg latency (ms)"] = st.column_config.NumberColumn(format="localized")
    st.dataframe(dd.eval_table(evals), hide_index=True, width="stretch", column_config=fmt)

    acc = dd.eval_accuracy_long(evals)
    chart = alt.Chart(acc).mark_bar().encode(
        x=alt.X("field:N", title=None, sort=dd.SCORED_FIELDS),
        xOffset=alt.XOffset("label:N"),
        y=alt.Y("accuracy:Q", title="Accuracy", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("label:N", title="Prompt · model",
                        scale=alt.Scale(domain=acc["label"].unique().tolist(), range=EVAL_BLUES)),
        tooltip=[alt.Tooltip("label:N", title="Setup"), alt.Tooltip("field:N", title="Field"),
                 alt.Tooltip("accuracy:Q", title="Accuracy", format=".0%")],
    ).properties(height=320)
    st.altair_chart(chart, width="stretch")
    st.caption("Share of the 50 gold issues where the model's label matched mine, per field and setup.")
    st.warning("Known limitations: one labeller, 50 issues and one run per setup (±1 issue = ±2 pts); "
               "clusters are weak (silhouette 0.075) and themes are named from each cluster's 10 central issues.")


def try_a_ticket() -> None:
    used = st.session_state.setdefault("tries_used", 0)
    if used >= MAX_TRIES:
        st.info(f"Thanks for trying it! You've used all {MAX_TRIES} tries for this session. "
                "The other tabs show the full analysis of the real issues.")
        return
    counter = st.empty()  # filled at the end, so it reflects this run's try
    text = st.text_area("Paste a support ticket", max_chars=MAX_TICKET_CHARS, height=180)
    if st.button("Extract insight", disabled=not text.strip()):
        from sti.extract import extract_one  # openai only; imported on demand

        st.session_state["tries_used"] = used + 1
        with st.spinner("Asking the model..."):
            try:
                insight, log = extract_one(text, config.CHEAP_MODEL)
            except Exception as e:
                insight, log = None, None
                st.error(f"Extraction failed: {type(e).__name__}")
        if log is not None:
            if insight is None:
                st.warning("The model's answer failed validation twice.")
            else:
                st.json(insight.model_dump())
            st.caption(f"valid={log['valid']} · retried={log['retried']} · "
                       f"quote_found={log['quote_found']} · {log['latency_ms']} ms")
    left = MAX_TRIES - st.session_state["tries_used"]
    counter.caption(f"{left} of {MAX_TRIES} tries left this session · max {MAX_TICKET_CHARS:,} characters"
                    + ("" if left else " · this was your last try"))


# --- page -------------------------------------------------------------------

def main() -> None:
    st.set_page_config(page_title="Supabase ticket insights", page_icon="🎫", layout="wide")
    st.title("Supabase support-ticket insights")
    if not (APP_DATA / "themes.json").exists():
        st.error("app_data/ is missing; run `make app-data`.")
        return
    issues, themes, evals = load()
    f = sidebar_filters(issues)
    df = dd.filter_issues(issues, **f)
    st.caption(f"{len(issues)} GitHub issues from supabase/supabase, labelled by an LLM and grouped "
               f"into themes. Showing {len(df)} after filters.")

    names = ["Overview", "Themes", "Issue explorer", "Model quality"]
    if config.LLM_API_KEY:
        names.append("Try a ticket")
    tabs = st.tabs(names)
    with tabs[0]:
        overview(df, themes)
    with tabs[1]:
        themes_tab(df, themes)
    with tabs[2]:
        explorer(df)
    with tabs[3]:
        model_quality(evals)
    if config.LLM_API_KEY:
        with tabs[4]:
            try_a_ticket()


main()
