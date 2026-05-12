# news-analysis (pipeline)

Python pipeline + GitHub Actions workflows that feed the New Wave Supabase
project. Split out from the main repo so its GH Actions can run on
public-repo unlimited minutes instead of the private repo's quota.

The pipeline fetches RSS articles per sector, extracts pain problems via
LLM, clusters them, generates startup ideas, dedupes ideas + clusters via
embedding similarity + LLM judge, tags tickers, and matches articles to
curated investment themes. All output lands in Supabase tables consumed
by the web app (separate private repo).

## What's where

```
src/
├── main.py            entry point: python -m src.main --sector defense
├── fetch.py           RSS pull, hash-based dedup, local cache
├── extract.py         article -> problems[] (LLM)
├── cluster.py         problems -> clusters[] (LLM)
├── cluster_dedupe.py  per-run cluster -> canonical match (embedding + judge)
├── ideate.py          cluster -> ideas[] (LLM)
├── dedupe.py          per-idea -> canonical match (embedding + judge)
├── embeddings.py      OpenRouter embedding wrapper + backfill main()
├── themes.py          pain-signals momentum merge (LLM + cache table)
├── tickers.py         article -> mentioned tickers (LLM + backfill main())
├── theme_match.py     article -> stock theme links (LLM + backfill main())
├── storage.py         Supabase write helpers
├── llm.py             OpenRouter client + chat_json/chat_text
└── output.py          local markdown digest writer

config/
└── sources-new-wave.yaml   RSS feeds keyed by sector

.github/workflows/
├── daily.yml          scheduled twice-daily ingest, 12-sector matrix
├── tickers.yml        manual backfill for articles.tickers IS NULL
├── theme_match.yml    manual backfill for unmatched ticker-tagged articles
├── themes.yml         manual recompute of pain_theme_snapshots
└── embeddings.yml     manual backfill for ideas + clusters embeddings
```

## Secrets

Set these in **GitHub Actions secrets** on this repo (Settings → Secrets
and variables → Actions):

| Name | Value |
|---|---|
| `OPENROUTER_API_KEY` | https://openrouter.ai/keys — same key as the web app uses for chat |
| `SUPABASE_URL` | Supabase project URL |
| `SUPABASE_SERVICE_ROLE_KEY` | Service role key (NOT the anon key — pipeline bypasses RLS) |

Local dev: copy `.env.example` to `.env` and fill in.

## Running

```bash
pip install -r requirements.txt
python -m src.main --sector defense
```

Available sectors are the top-level keys in `config/sources-new-wave.yaml`.
The full daily matrix runs all of them in parallel via `daily.yml`.

Backfill workflows are manual (`workflow_dispatch`):

- `tickers.yml --limit N` — tag legacy articles where `tickers IS NULL`
- `theme_match.yml --limit N` — match legacy articles where `theme_matched_at IS NULL`
- `embeddings.yml --target {ideas,clusters,all} --limit N` — embed legacy rows
- `themes.yml --sectors all` — recompute pain-signal momentum snapshots

## Schema contract

This pipeline assumes a specific Supabase schema. See [`SCHEMA.md`](./SCHEMA.md)
for the tables, columns, and RPCs it depends on. Migrations live in the
**web app repo**, not here — when adding a column the pipeline writes to,
apply the migration first, then push pipeline code.

## What's NOT in this repo

- Web app (`web/`) — Next.js dashboard, lives in the private main repo.
- Migrations (`supabase/migrations/`) — same.
- Per-environment Supabase config — same.

Both repos talk to the same Supabase project via env vars.

## Public-repo security note

This repo is public so GitHub Actions runs on unmetered minutes.
**Secrets are not exposed**: they're stored in GitHub Actions secrets,
which stay private regardless of repo visibility. What IS public: the
Python pipeline source, RSS feed list, LLM prompts, and workflow YAML.
None of that is competitively sensitive — the actual moat is the
accumulated Supabase data (articles, ideas, brainstorms, dismissals,
manual merges) which lives entirely behind authentication.
