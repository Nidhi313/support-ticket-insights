# Data sources

## GitHub issues (real tickets)
- Source: supabase/supabase, official GitHub REST API
- What: 2,000 newest issues, PRs and empty bodies removed
- Kept: number, title, body (cut to 2,000 chars), labels, created_at, state
- Privacy: no usernames or user fields stored
- Raw text not committed; rebuild with `make data`
- Note: API paging switched to cursor links (GitHub caps page numbers at 100)

## Bitext (labelled benchmark)
- Source: Hugging Face, bitext/Bitext-customer-support-llm-chatbot-training-dataset
- Synthetic, used only to benchmark models and train the baseline
- Licence: copy it from the Hugging Face page
- 550 benchmark rows (50 per category, seed 42), the rest for training, no overlap