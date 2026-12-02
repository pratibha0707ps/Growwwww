# PRD — Groww Mutual Fund FAQ Assistant

**Status:** Draft
**Project type:** Demo / working prototype
**Corpus owner:** HDFC Mutual Fund
**Primary site:** [https://groww.in/](https://groww.in/)

---

## 1. Overview

We are building a small **FAQ assistant** that answers factual questions about mutual fund schemes using **only official public pages**.

Example questions the assistant must handle:

- Expense ratio
- Exit load
- Minimum SIP
- Lock-in (ELSS)
- Riskometer
- Benchmark
- How to download statements / capital-gains statement

**Hard rule:** every answer must include **one source link** and contain **no advice**.

---

## 2. Problem & Who This Helps

Retail investors comparing mutual fund schemes have to hunt through long scheme pages for simple facts. Support and content teams answer the same repetitive mutual fund questions every day.

- **Primary users:** Retail users comparing schemes.
- **Secondary users:** Groww support and content teams answering repetitive MF questions.

---

## 3. Goals & Non-Goals

### Goals

- Answer factual MF scheme questions accurately from a fixed, official corpus.
- Always cite exactly one official source URL per answer.
- Politely refuse opinionated / advisory / portfolio questions.
- Demonstrate a clean, professional UI suitable for a product like Groww.
- Explicitly showcase each RAG stage (Loading → Chunking → Embedding → Retrieval → Generation).

### Non-Goals

- **No investment advice.** No buy/sell/hold recommendations.
- **No performance claims.** Do not compute or compare returns; link to the official factsheet if asked.
- **No scraping beyond the approved corpus.** Do not follow or scrape internal links on the listed pages.
- **No third-party sources.** No blogs, aggregators, or screenshots of app back-ends.

---

## 4. Corpus Scope

**One AMC:** HDFC Mutual Fund
**Schemes:** 3–5 schemes (large-cap, flexi-cap, ELSS, mid-cap)

| # | Page | URL |
|---|------|-----|
| 1 | AMC overview — HDFC Mutual Fund | https://groww.in/mutual-funds/amc/hdfc-mutual-funds |
| 2 | Large Cap — HDFC Large Cap Fund Direct Growth | https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth |
| 3 | Flexi Cap — HDFC Flexi Cap Direct Plan Growth | https://groww.in/mutual-funds/hdfc-equity-fund-direct-growth |
| 4 | ELSS — HDFC ELSS Tax Saver Fund Direct Plan Growth | https://groww.in/mutual-funds/hdfc-elss-tax-saver-fund-direct-plan-growth |
| 5 | Mid Cap — HDFC Mid Cap Fund Direct Growth | https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth |

> **Constraint:** Scrape **only** these 5 pages. Do not crawl internal links or any other pages.

---

## 5. Functional Requirements

### FR-1 — Factual Q&A

- Answer only factual queries about the schemes in the corpus.
- Supported intents: expense ratio, exit load, minimum SIP, lock-in (ELSS), riskometer, benchmark, statement download.
- Answers must be **≤ 3 sentences**.

### FR-2 — Mandatory Citation

- Every answer includes **exactly one** clickable source link pointing to the relevant approved page.
- Answer ends with metadata: `Last updated from sources: <date>`.

### FR-3 — Refusal of Advice

- Detect opinionated / portfolio / advisory queries, e.g. "Should I buy HDFC Flexi Cap?", "Is this good for me?".
- Respond with a polite, facts-only message and include a relevant educational link instead of a recommendation.

### FR-4 — Transparency

- Clearly state the answer source and the last-updated date.
- Do not fabricate figures; if a fact is not present in the corpus, say so and link to the scheme page.

---

## 6. UI / UX Requirements

- **Layout:** Similar to Claude / ChatGPT — answers scroll at the top, question input box pinned at the bottom.
- **Welcome state:** A welcoming line (e.g., "Hi! Ask me anything factual about HDFC mutual fund schemes.").
- **Suggested questions:** Exactly 3 example questions shown on the welcome screen.
- **Persistent disclaimer:** Note reading **"Facts-only. No investment advice."**
- **Visual quality:** Professional, modern, production-grade styling that Groww could realistically ship.
- **Answer presentation:** Clean answer text + a single, clearly labeled citation link.

### Suggested example questions (initial set)

1. What is the expense ratio of HDFC Flexi Cap Fund Direct Growth?
2. What is the ELSS lock-in period for HDFC ELSS Tax Saver Fund?
3. What is the minimum SIP amount for HDFC Mid Cap Fund Direct Growth?

---

## 7. Key Constraints

| Constraint | Requirement |
|------------|-------------|
| **Public sources only** | Only the 5 approved public pages. No back-end screenshots, no third-party blogs. |
| **No PII** | Do not accept or store PAN, Aadhaar, account numbers, OTPs, emails, or phone numbers. |
| **No performance claims** | Do not compute or compare returns; link to the official factsheet if asked. |
| **Clarity & transparency** | Answers ≤ 3 sentences; include "Last updated from sources: ". |

---

## 8. RAG Architecture

Each stage must be **explicitly implemented and visible** in the codebase. Each stage is delivered as a distinct implementation phase.

| Stage | Description | Implementation notes |
|-------|-------------|----------------------|
| **1. Loading** | Fetch the 5 approved public pages only | No link-following / crawling; store raw page text + URL as source metadata |
| **2. Chunking** | Split page content into retrieval units | Strategy: **to be chosen by the LLM coding agent** (document the rationale) |
| **3. Embedding** | Embed chunks | Model: **`all-MiniLM-L6-v2`** |
| **4. Retrieval** | Retrieve top-k relevant chunks per query | Vector DB: **ChromaDB**; attach source URL to every chunk |
| **5. Generation** | Produce a ≤3-sentence factual answer with one citation | LLM via **Groq**; enforce refusal + citation rules in the prompt layer |

### Tech Stack

| Component | Choice |
|-----------|--------|
| Embedding model | `all-MiniLM-L6-v2` |
| Vector database | ChromaDB |
| LLM provider | Groq — API keys: https://console.groq.com/keys |
| LLM model | `qwen/qwen3.8-27b` *(see Open Questions)* |
| Frontend | Chat-style UI (input pinned to bottom) |

### Pipeline sketch

```
Approved URLs (5)
      │
      ▼
[Loading]  fetch page text + URL metadata
      │
      ▼
[Chunking] split into chunks (strategy: TBD by coding agent)
      │
      ▼
[Embedding] all-MiniLM-L6-v2 → vectors
      │
      ▼
[ChromaDB] store vectors + chunk text + source URL
      │
      ▼
User question ──embed──▶ [Retrieval] top-k chunks
      │
      ▼
[Generation] Groq LLM + guardrails (3 sentences, 1 citation, no advice)
      │
      ▼
Answer + citation link + "Last updated from sources: <date>"
```

---

## 9. Answer Contract

Example compliant answer:

> The expense ratio of HDFC Flexi Cap Fund Direct Growth is listed on its official scheme page.
> Source: https://groww.in/mutual-funds/hdfc-equity-fund-direct-growth
> *Last updated from sources: 2026-12-02*

Example refusal:

> I can only share factual scheme information and can't give buy/sell recommendations.
> You can compare scheme details here: https://groww.in/mutual-funds/amc/hdfc-mutual-funds
> *Facts-only. No investment advice.*

---

## 10. Acceptance Criteria

- [x] Corpus limited to the 5 approved URLs; crawler does not follow internal links.
- [x] All RAG stages (Loading, Chunking, Embedding, Retrieval, Generation) are separate, identifiable modules.
- [x] Embeddings use `all-MiniLM-L6-v2`; vectors stored in ChromaDB.
- [x] Answers are ≤ 3 sentences and include exactly one source link.
- [x] "Last updated from sources: <date>" present on every answer.
- [x] Advisory questions are politely refused with an educational link.
- [x] No PII fields exist anywhere in UI or storage.
- [x] No returns/performance computation anywhere in the system.
- [x] UI matches the specified chat layout with welcome line, 3 examples, and disclaimer.

### Acceptance evidence (Phase 7)

| Criterion | Evidence |
|-----------|----------|
| 5 approved URLs, no link-following | `tests/test_corpus_allowlist.py`; `tests/test_loader.py`; `config/corpus.yaml` |
| Separate stage modules | `src/stages/loader.py`, `chunker.py`, `embedder.py`, `retriever.py`, `generator.py`; one test file per stage |
| MiniLM + ChromaDB | `tests/test_embedder.py`, `tests/test_chroma_store.py`; `/api/health` → `embedding_model`, `collection_count=59` |
| ≤3 sentences, one citation | `tests/test_generator.py`; `tests/test_api.py::test_chat_returns_one_allowlisted_citation`; `./groww demo` (12/12) |
| `last_updated` on every answer | `tests/test_api.py`; `tests/test_resilience.py::test_stale_manifest_date_is_used_on_the_answer`; `./groww demo` |
| Advice refused with a link | `tests/test_api.py::test_advice_is_refused_before_retrieval`; `./groww demo` (`refusal-advice`) |
| No PII in UI or storage | `tests/test_privacy.py` (six kinds + client IP); `./groww drill pii` (`leaks: none`); `tests/test_ui.py` |
| No performance computation | `tests/test_api.py::test_performance_is_refused_and_links_scheme_page`; chunker excludes returns/performance rows; `./groww demo` |
| Required chat layout | `tests/test_ui.py`; Phase 6 browser checks at 360/768/1440px; `ui/index.html` |

---

## 11. Out of Scope

- Multi-AMC coverage or any AMC besides HDFC Mutual Fund.
- Real-time NAV or market data.
- User accounts, portfolios, or transaction flows.
- Returns comparison / performance analytics.
- Scraping or index generation during runtime (corpus is built offline).

---

## 12. Open Questions & Risks

1. **LLM model ID** — ✅ **RESOLVED (2026-12-01):** `qwen/qwen3.8-27b` is listed in Groq's live `/v1/models`; pinned in `.env`.
2. **Chunking strategy** — ✅ **RESOLVED:** facts-first, structure-aware chunks; holdings/performance/directory tables excluded (`Data/architecture.md` §5).
3. **Staleness** — ✅ **RESOLVED:** manual refresh via `./groww ingest`; versioned Chroma collection, manifest date surfaced in `/api/health`, `/api/sources` and every answer (`README.md` → Refreshing sources).
4. **Fact coverage** — if a requested fact isn't explicitly present in scraped text, the assistant must say so rather than infer.
