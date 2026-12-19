# Support Ticket Insights

**Turns 2,000 messy GitHub issues into the top 3 things a product team should fix, in 10 seconds.**

An LLM pipeline reads real Supabase GitHub issues, pulls out a structured insight from each one (issue, area, urgency, mood, quote), groups them into themes, and ranks the themes so a product manager knows what to fix first. Every LLM output is validated and tested against 50 issues I labelled by hand.

**Live demo:** [TODO Cloud Run URL]

![Dashboard screenshot](docs/screenshot.png)

---

## The 10-second insight

| # | Theme | Issues | % high urgency | Suggested fix |
|---|---|---|---|---|
| 1 | TODO | TODO | TODO | TODO |
| 2 | TODO | TODO | TODO | TODO |
| 3 | TODO | TODO | TODO | TODO |

*Ranking is done by code, not the LLM: score = theme size × average urgency (low=1, medium=2, high=3).*

---

## How it works

```
GitHub API ──► fetch_issues ──► extract (LLM, JSON schema) ──► validate + retry ──► cluster (embeddings + KMeans) ──► themes (LLM) ──► rank (code) ──► Streamlit app on Cloud Run
                                       │
                                       └── evaluate: 50 hand-labelled issues
```

1. **Fetch:** pulls about 2,000 recent issues from `supabase/supabase` through the official GitHub REST API. Pull requests and user fields are dropped.
2. **Extract:** one LLM call per issue returns `TicketInsight` (issue, area, urgency, mood, quote) using JSON Schema mode built from a Pydantic model.
3. **Validate:** Pydantic checks every output. On a validation error the call retries once with the error added to the prompt, then gives up and logs it. A `quote_found` check confirms the quote really appears in the issue.
4. **Cluster:** embeds each extracted issue with `all-MiniLM-L6-v2` (local, free) and picks k for KMeans by silhouette score.
5. **Themes:** the strong model names each cluster and suggests a fix, validated as a Pydantic `Theme`.
6. **Rank:** plain Python scores and ranks themes, so the ranking is explainable.

---

## Models

| Role | Model | Why |
|---|---|---|
| Extraction (cheap) | `openai/gpt-oss-20b` on Groq | Open-weight, supports JSON Schema mode, fast |
| Themes + comparison (strong) | `openai/gpt-oss-120b` on Groq | Same family, larger, so the comparison is clean |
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

23 tests, no real API calls. The LLM client is mocked, so tests are free and repeatable.
- Schema: valid passes; wrong urgency, missing field and over-long issue fail.
- Extraction: valid first try, retry then valid, retry then fail, `quote_found` true/false/empty, settings passed through (model, reasoning effort, prompt version).
- Fetch: pull requests dropped, no user fields, body capped at 2,000 characters.

```
pytest
```

---

## Run it

```
git clone <repo> && cd support-ticket-insights
cp .env.example .env        # add your Groq key
docker build -t sti . && docker run -p 8080:8080 --env-file .env sti
```
Open http://localhost:8080.

Without Docker:
```
pip install -r requirements.txt
python -m sti.evaluate              # score against the gold set
python -m sti.run_batch --limit 300 # extract insights
streamlit run src/sti/app.py
```

---

## Deployed on Google Cloud

| Piece | GCP service |
|---|---|
| Build | Cloud Build builds the Docker image from source |
| Image | Artifact Registry |
| App | Cloud Run (scales to zero, min 0 / max 1 instance) |
| API key | Secret Manager, passed to the app as an env var |
| Cost guard | $1 budget alert |

Runs inside the GCP free tier. The app image uses a slim `requirements-app.txt`, so it stays small.

---

## Data and privacy

| Source | Use | Licence / terms |
|---|---|---|
| Supabase GitHub issues | Main data, gold set | Public issues via the official GitHub API |
| Bitext customer support dataset | Loaded as a labelled benchmark | CDLA-Sharing-1.0, synthetic |

- No usernames or user fields are stored.
- Raw issue text is not committed. Only my labels (`gold_50_labels.csv`) are.
- The prompt tells the model never to quote emails or personal details.

See `DATA_SOURCE.md` and `LABELLING.md`.

---

## Project structure

```
prompts/            extract_v1.txt, extract_v3.txt, theme_v1.txt
src/sti/            fetch_issues, schema, extract, evaluate, run_batch, cluster, themes, scoring, app
data/labels/        gold_50_labels.csv (committed)
app_data/           themes.json, insights.csv for the demo
tests/
Dockerfile
```

---

## Limitations and next steps
- 50 gold labels from one labeller (me). A second labeller would show how much the labels themselves disagree.
- One repository. The pipeline is repo-agnostic and could run on any public issue tracker.
- Next: score on the Bitext benchmark, a daily refresh job (Cloud Scheduler), prompt-injection screening with `llama-prompt-guard-2`.
