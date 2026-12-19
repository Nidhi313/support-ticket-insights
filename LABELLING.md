# Labelling guide (gold_50)

## Urgency
- **high**: production down, data loss, or a security problem
- **medium**: something is broken, but there's a workaround
- **low**: a question, a docs issue, or a feature request

## Other rules
- **area**: pick the main product area. If it's unclear, use `other`
- **mood**: judge it from the writer's tone, not from the bug itself
- **issue**: describe the problem in your own words, 15 words max
- **quote**: copy one exact sentence from the issue text
- If you're unsure, pick `medium` or `other` and move on (about 1 min per issue)
- Area = the team that would fix it 
- Docker or .env setup goes to self_hosted 
- Supabase.com login, DNS or restore goes to platform 
- Studio: something on a dashboard screen looks or acts wrong
- Database: Postgres itself, or SQL, the CLI's db commands, or the Data API
- Platform: the account, projects, billing, network, backups or restores
- The marketing site (apps/www) or spam goes to other 
- A CLI ticket gets the area of its command