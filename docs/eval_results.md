# Extraction eval results

Gold set: `data/labels/gold_50_labels.csv` (50 hand-labelled supabase/supabase issues).
Run on 2026-12-11 with `python -m sti.evaluate`, `reasoning_effort=low`, `temperature=0`, one run per setup.

| Setup | Model | Prompt |
|---|---|---|
| A | `openai/gpt-oss-20b` | `prompts/extract_v1.txt` |
| B | `openai/gpt-oss-20b` | `prompts/extract_v3.txt` |
| C | `openai/gpt-oss-120b` | `prompts/extract_v3.txt` |

| Metric | A) v1 + CHEAP | B) v3 + CHEAP | C) v3 + STRONG |
|---|---:|---:|---:|
| area accuracy | 72% (36/50) | 78% (39/50) | 88% (44/50) |
| urgency accuracy | 64% (32/50) | 64% (32/50) | 74% (37/50) |
| mood accuracy | 56% (28/50) | 60% (30/50) | 86% (43/50) |
| valid | 100% | 100% | 100% |
| quote_found | 90% | 90% | 92% |
| avg output tokens | 126 | 121 | 156 |
| avg latency (ms) | 2,933 | 2,810 | 1,795 |
| API errors | 0 | 0 | 0 |

v3 changes only the `platform` and `self_hosted` area definitions in v1.
v3 beat v1 on area accuracy with the cheap model, so C uses v3 with the strong model.

## Caveats

- n = 50, one run each: one issue = 2 points. Repeat runs with the same settings have varied by 1 issue per field.
- Latency depends on Groq load at the time of the run.
- Per-issue outputs: `data/out/eval_20261211_*.jsonl` (not committed).
