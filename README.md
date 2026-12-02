# Groww Mutual Fund FAQ Assistant

Facts-only FAQ assistant for **HDFC Mutual Fund** schemes. Answers expense ratio,
exit load, minimum SIP, ELSS lock-in, riskometer, benchmark and statement-download
questions using **only 5 approved Groww pages**. Every answer carries exactly one
source link.

> **Facts-only. No investment advice.**

## Sources (the only pages this project may read)

| # | Page | URL |
|---|------|-----|
| 1 | AMC overview | https://groww.in/mutual-funds/amc/hdfc-mutual-funds |
| 2 | Large Cap | https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth |
| 3 | Flexi Cap | https://groww.in/mutual-funds/hdfc-equity-fund-direct-growth |
| 4 | ELSS | https://groww.in/mutual-funds/hdfc-elss-tax-saver-fund-direct-plan-growth |
| 5 | Mid Cap | https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth |

Defined once, in `config/corpus.yaml`. Internal links are never followed.

## Quickstart

This machine has no Xcode CLT, so `make` itself doesn't run — use `./groww`
(same targets, plain `sh`). The `Makefile` stays for CI/other machines.

```bash
./groww install
./groww check-model
./groww ingest
./groww dev
./groww demo
./groww drill pii
./groww drill resilience
./groww test
./groww lint
```

`./groww demo` runs against a live `./groww dev` in another terminal; the drills
run offline. `./groww ingest` needs network access to the five Groww pages.
The UI is static HTML/CSS/JS served by FastAPI — no Node build step.

## Layout

```
config/     corpus allowlist, settings, prompts
src/
  stages/   STAGE 1 loading · 2 chunking · 3 embedding · 4 retrieval · 5 generation
  guardrails/  PII, intent, output validators
  store/    ChromaDB helpers
  api/      FastAPI app
storage/    generated artifacts only (raw/, chunks/, chroma/, manifest.json,
              embeddings.cache.json, embedding.log, current_collection)
Data/       project docs (PRD, architecture, implementation plan)
tests/      unit per stage + golden answers
ui/         chat front-end (static, served by FastAPI)
scripts/    check_groq_model.py, demo.py, pii_drill.py, resilience_drill.py
```

### API

| Method | Path | Purpose |
|--------|------|---------|
| `GET` | `/` | chat shell (welcome, transcript, composer) |
| `POST` | `/api/chat` | `{"message": "..."}` → answer or refusal (one citation + manifest date) |
| `GET` | `/api/sources` | the 5 allowlisted pages with per-page dates |
| `GET` | `/api/examples` | the 3 welcome-screen questions |
| `GET` | `/api/metrics` | request/refusal counters + per-stage latency (no request data) |
| `GET` | `/api/health` | liveness + collection count + manifest date |
| `GET` | `/api/info` | service metadata (moved off `/` when the UI shipped) |

## Status

| Phase | Stage | State |
|-------|-------|-------|
| 0 | Scaffold | **done** — all gates green, `GROQ_MODEL=qwen/qwen3.8-27b` verified live |
| 1 | Loading | **done** — 5/5 pages, facts extracted from `__NEXT_DATA__` |
| 2 | Chunking | **done** — 59 fact-first chunks; performance/holdings/directory excluded |
| 3 | Embedding | **done** — `all-MiniLM-L6-v2` (rev pinned), cosine Chroma, cached embeddings |
| 4 | Retrieval | **done** — deterministic intent/scheme filters, fallback ladder, golden set 21/21 |
| 5 | Generation | **done** — Groq JSON answers, PII/advice/performance/scope refusals, grounded numbers |
| 6 | UI | **done** — static chat shell, 3 examples, one citation per answer, 360/768/1440 layout verified |
| 7 | Hardening | **done** — request IDs/metrics, PII + resilience drills, 12-question demo, PRD evidence |

## Refreshing sources

1. Change URLs only in `config/corpus.yaml` (never in code).
2. Run `./groww ingest` — loader → chunker → embedder → versioned Chroma collection.
3. Run `./groww test` (golden retrieval and answer sets must stay green).
4. Run `./groww drill pii && ./groww drill resilience`.
5. Start `./groww dev` and run `./groww demo` for the 12-question live check.

A failed ingest never promotes its collection; the previous `mf_faq_v{n}` stays
live. `GET /api/health` shows the active collection and manifest date.

## Demo & drills

- `./groww demo` — 12 questions (7 facts, 3 refusals, 2 edge cases) against a
  running API; writes `storage/drills/demo.json`.
- `./groww drill pii` — sends every PII kind, captures API logs, fails if any raw
  identifier appears; writes `storage/drills/pii.log`.
- `./groww drill resilience` — Groq timeout, empty collection, stale manifest;
  writes `storage/drills/resilience.json`.

Generated drill evidence lives under `storage/drills/` and is gitignored.

### Environment (this machine)

- No Xcode CLT ⇒ `make`, `git`, system `python3` are unavailable shims.
- Runtime provisioned with **uv**: `~/.local/bin/uv`, managed CPython 3.12.16, `.venv`.
- Use `./groww <cmd>` for every task.
- Phase 1 deps (httpx, trafilatura, bs4, lxml) installed. `sentence-transformers`
  and `chromadb` (+ torch) are installed at Phase 3 via `./groww install`.

Plan: `Data/Implementation.md` · Architecture: `Data/architecture.md` · PRD: `Data/PRD.md`

## Constraints

- Public sources only — the 5 URLs above, no blogs, no app back-ends.
- No PII accepted or stored (PAN, Aadhaar, account numbers, OTPs, emails, phones).
- No performance claims or returns comparisons — link to the scheme page instead.
- Answers ≤ 3 sentences, with `Last updated from sources: <date>`.
