# Support Ticket Insights

**Turns 271 real Supabase GitHub issues into the top 3 things a product team should fix, in 10 seconds.**

An LLM pipeline reads real Supabase GitHub issues, pulls out a structured insight from each one (issue, area, urgency, mood, quote), groups them into themes, and ranks the themes so a product manager knows what to fix first. Every LLM output is validated, and extraction is scored against 50 issues I labelled by hand.

**Live demo:** [TODO Streamlit URL](TODO)

![Dashboard screenshot](docs/screenshot.png)

---

## The 10-second insight

| # | Theme | Issues | % high urgency | Suggested fix |
|---|---|---|---|---|
| 1 | Login failures across auth methods | 51 | 33% | Add detailed error handling and clearer messages for failed auth requests, and update the docs with troubleshooting steps for common login errors. |
| 2 | Quota limits block projects | 46 | 46% | Add a clearer error message and automatic quota bypass for zero-usage cases, and update docs with troubleshooting steps. |
| 3 | Documentation examples fail | 67 | 0% | Add automated tests that run all documentation code snippets and config examples against the current SDK versions, updating any failing examples before release. |

*Ranking is done by code (`scoring.py`), not the LLM: score = theme size × average urgency (low=1, medium=2, high=3). Docs issues are the biggest theme but rank third because none are high urgency.*
*Theme names and fixes are unedited LLM output, shown as drafts. A human should review them before acting on them (for example, "quota bypass" in #2 is not a fix I would ship as is).*

---

## How it works

```
GitHub API ──► fetch_issues ──► extract (LLM, JSON schema) ──► validate + retry ──► cluster (embeddings + KMeans) ──► themes (LLM) ──► rank (code) ──► Streamlit dashboard
                                       │
                                       └── evaluate: 50 hand-labelled issues
```

1. **Fetch:** pulls recent issues from `supabase/supabase` through the official GitHub REST API. Pull requests and user fields are dropped.
2. **Extract:** one LLM call per issue returns `TicketInsight` (issue, area, urgency, mood, quote) using JSON Schema mode built from a Pydantic model. 271 issues processed.
3. **Validate:** Pydantic checks every output. On a validation error the call retries once with the error added to the prompt, then gives up and logs it. A `quote_found` check confirms the quote really appears in the issue.
4. **Cluster:** embeds each extracted issue with `all-MiniLM-L6-v2` (local, free) and picks k for KMeans by silhouette score (k=6).
5. **Themes:** the strong model names each cluster and suggests a fix, validated as a Pydantic `Theme`.
6. **Rank:** plain Python scores and ranks themes, so the ranking is explainable.
7. **Dashboard:** Streamlit app with 5 tabs: Overview, Themes, Issue explorer, Model quality, Try a ticket.

---

## Models

| Role | Model | Why |
|---|---|---|
| Extraction | `openai/gpt-oss-120b` on Groq, prompt v3, low reasoning | Best accuracy on the gold set (see below) |
| Themes | `openai/gpt-oss-120b` on Groq | Same model, better judgement on naming |
| Comparison baseline | `openai/gpt-oss-20b` on Groq | Cheaper model, used to measure what the bigger model buys |
| Embeddings | `all-MiniLM-L6-v2` | Runs locally, free |

The code uses the OpenAI-compatible API, so the provider and models are set only in `.env`. Swapping models needs no code change.

---

## Evaluation (50 hand-labelled issues)

| Setup | Area | Urgency | Mood | Valid JSON | Quote found | Avg output tokens | Avg latency |
|---|---|---|---|---|---|---|---|
| 20b, prompt v1, low reasoning | 72% | 64% | 56% | 100% | 90% | 126 | 2.9 s |
| 20b, prompt v3, low reasoning | 78% | 64% | 60% | 100% | 90% | 121 | 2.8 s |
| **120b, prompt v3, low reasoning** | **88%** | **74%** | **86%** | **100%** | **92%** | 156 | 1.8 s |

One run each on 50 issues, so one issue is 2 points. Repeat runs moved by about one issue per field. The 120b lead is well outside that noise. The v3 gain on 20b (3 issues) is small.

### What I learned
- **Low reasoning cut output tokens by 79%.** On a 5-issue check, medium reasoning took about 13 times longer and gained only one match, so low became the default.
- **Most misses were my definitions, not the model.** 9 of the 14 area misses were platform vs self_hosted. Tightening those two definitions (v3) fixed self_hosted, but platform barely moved.
- **The bigger model paid off on judgement, not format.** Both models gave 100% valid JSON, but 120b lifted mood accuracy from 60% to 86% for about 30% more output tokens.
- **A targeted rule can backfire.** Prompt v2 added a self_hosted rule and made area accuracy worse on the same issues, so I dropped it.
- **Temperature 0 is not deterministic.** The same issue returned a different quote on two runs, which is why I evaluate on 50 issues, not 5.
- **Sometimes the gold label is the debate.** Some issues fit two areas. I kept a written rule for each so labels stay consistent.

---

## Tests

49 tests, no real API calls. The LLM client is mocked, so tests are free and repeatable.
- Schema: valid passes; wrong urgency, missing field and over-long issue fail.
- Extraction: valid first try, retry then valid, retry then fail, `quote_found` true/false/empty, settings passed through (model, reasoning effort, prompt version).
- Fetch: pull requests dropped, no user fields, body capped at 2,000 characters.
- Cluster, themes and scoring: k selection, theme output validated, ranking order.
- Dashboard data: the numbers each tab shows are computed correctly.

```
pytest
```

---

## Run it

Dashboard only (uses the committed `app_data/`):
```
git clone <repo> && cd support-ticket-insights
cp .env.example .env        # add your Groq key (only needed for "Try a ticket")
pip install -r requirements.txt
streamlit run src/sti/app.py
```

With Docker:
```
docker build -t sti . && docker run -p 8080:8080 --env-file .env sti
```
Open http://localhost:8080.

Full pipeline:
```
pip install -e .
python -m sti.evaluate              # score against the gold set
python -m sti.run_batch --limit 300 # extract insights
python -m sti.cluster
python -m sti.themes --model strong
python -m sti.build_app_data
```

---

## Deployment

The live demo runs on **Streamlit Community Cloud**. The Groq key is stored in Streamlit secrets and read as an environment variable, never committed.

The app also ships as a slim Docker image (app-only dependencies, port 8080, about 194 MB compressed), built and tested locally and ready for Google Cloud Run.

"Try a ticket" is limited to 2,000 characters and 5 tries per session to protect the free API quota.

---

## Data and privacy

| Source | Use | Licence / terms |
|---|---|---|
| Supabase GitHub issues | Main data, gold set | Public issues via the official GitHub API |

- No usernames or user fields are stored.
- Raw issue text is not committed. Only my labels (`gold_50_labels.csv`) and the dashboard data are.
- The prompt tells the model never to quote emails or personal details.

See `DATA_SOURCE.md` and `LABELLING.md`.

---

## Project structure

```
prompts/            extract_v1/v2/v3.txt, theme_v1.txt
src/sti/            fetch_issues, schema, extract, evaluate, run_batch, label_tool,
                    cluster, themes, scoring, build_app_data, dashboard_data, app
data/labels/        gold_50_labels.csv
app_data/           data for the dashboard
tests/
Dockerfile, requirements.txt (app only), pyproject.toml (full pipeline)
```

---

## Limitations and next steps
- 271 of 300 issues processed. The Groq free tier daily token limit stopped the batch.
- Clusters overlap (silhouette 0.075), so some theme names are rough. Theme names and fixes need a human check.
- 50 gold labels from one labeller (me). A second labeller would show how much the labels themselves disagree.
- One repository. The pipeline is repo-agnostic and could run on any public issue tracker.
- Next: deploy the Docker image on Cloud Run, a daily refresh job, prompt-injection screening with `llama-prompt-guard-2`, scoring on the Bitext support benchmark.
