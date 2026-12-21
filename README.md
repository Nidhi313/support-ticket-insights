# Support Ticket Insights

**Turns hundreds of messy support tickets into the top 3 things a product team should fix, in 10 seconds.**

Built on 271 real Supabase GitHub issues. An LLM pulls structured data from each ticket, groups the tickets into themes, and ranks the themes by size and urgency.

**[Live demo](https://support-ticket-insights.streamlit.app/)**

![Dashboard](docs/Screenshot 2026-12-21 202729.png)

---

## What it found

| # | Theme | Tickets | High urgency | Suggested fix (LLM draft) |
|---|---|---|---|---|
| 1 | Login failures across auth methods | 51 | 33% | Clearer auth error messages and login troubleshooting docs |
| 2 | Quota limits block projects | 46 | 46% | Fix false quota errors on zero-usage projects, clearer messages |
| 3 | Documentation examples fail | 67 | 0% | Automatically test doc snippets against current SDKs before release |

Ranking is done in code (size × average urgency), so it's explainable. Fixes are drafts for a human to review.

---

## How it works

```
Tickets ─► LLM extraction (JSON schema) ─► validate + retry ─► embed + cluster ─► LLM names themes ─► rank in code ─► dashboard
```

- **Extract:** each ticket becomes `{issue, area, urgency, mood, quote}`, enforced by a Pydantic schema. Invalid output is retried once with the error fed back.
- **Check:** every quote is verified to really appear in the ticket.
- **Cluster:** local embeddings (`all-MiniLM-L6-v2`) + KMeans.
- **Dashboard:** Overview, Themes, Issue explorer, Model quality, and **Try a ticket** (paste your own ticket and see the extraction live).

---

## Does the LLM get it right?

Scored against 50 tickets I labelled by hand:

| Model | Area | Urgency | Mood | Valid JSON |
|---|---|---|---|---|
| gpt-oss-20b | 78% | 64% | 60% | 100% |
| **gpt-oss-120b (used)** | **88%** | **74%** | **86%** | **100%** |

- The bigger model won on judgement (mood +26 points), not on format.
- Low reasoning effort cut output tokens by 79% with almost no accuracy loss.
- 49 automated tests with a mocked LLM, so they're free and repeatable.

---

## Stack

Python · Groq (OpenAI-compatible API) · Pydantic structured outputs · sentence-transformers · scikit-learn · Streamlit + Altair · Docker · pytest

The model provider is set only in `.env`, so swapping providers or models needs no code change.

---

## Run it

```
git clone https://github.com/Nidhi313/support-ticket-insights && cd support-ticket-insights
cp .env.example .env        # add your Groq key
docker build -t sti . && docker run -p 8080:8080 --env-file .env sti
```
Open http://localhost:8080. Without Docker: `pip install -r requirements.txt && streamlit run src/sti/app.py`.

To rerun the full pipeline: `pip install -e .`, then see the `Makefile`.

---

## Data and privacy

Public Supabase issues via the official GitHub API. No usernames are stored, and raw issue text is not committed.

## Limitations

- 271 tickets from one repo, with gold labels from one labeller.
- Themes overlap, so names and fixes need a human check.
- Next: Cloud Run deployment, a daily refresh, prompt-injection screening.
