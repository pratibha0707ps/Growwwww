# Architecture — Groww Mutual Fund FAQ Assistant

**Derived from:** `PRD.md`
**Project type:** Demo / working prototype
**Corpus:** HDFC Mutual Fund — 5 approved Groww pages
**Stack:** Python + `all-MiniLM-L6-v2` + ChromaDB + Groq LLM + chat-style web UI

---

## 1. Architectural Goals

| Goal | How the architecture satisfies it |
|------|-----------------------------------|
| Answers only from official pages | Corpus is a closed allowlist of 5 URLs; every retrieved chunk carries its `source_url`, and a validator rejects any citation outside the allowlist |
| Every answer cites exactly one source | Structural: retrieval returns chunks with URLs, generation must return `source_url` in a JSON schema, and the API rejects answers without it |
| No advice, no performance claims | Dedicated guardrail layer (intent classification + prompt + response validator + fallback templates) |
| Each RAG stage explicit | One module + one pipeline phase per stage: Loading, Chunking, Embedding, Retrieval, Generation |
| No PII | PII detection runs **before** the LLM call and **before** any logging; nothing is persisted per user |
| Facts stay fresh | Ingestion is a separate offline batch job; "last updated" comes from the ingest manifest |

---

## 2. High-Level Component Diagram

```mermaid
flowchart TB
    subgraph Offline["Offline ingestion (batch)"]
        A[Corpus allowlist<br/>config/corpus.yaml] --> B[Loading<br/>loader.py]
        B --> C[Raw store<br/>storage/raw/*.html + *.txt]
        B --> D[Ingest manifest<br/>storage/manifest.json]
        C --> E[Chunking<br/>chunker.py]
        E --> F[Embedding<br/>embedder.py<br/>all-MiniLM-L6-v2]
        F --> G[(ChromaDB<br/>collection: mf_faq_v1)]
    end

    subgraph Online["Online request path"]
        U[Browser UI<br/>chat layout] -->|POST /api/chat| H[FastAPI]
        H --> I[Guardrails<br/>input: PII / advice / scope]
        I -->|allowed| J[Embedding<br/>query vector]
        J --> K[Retrieval<br/>retriever.py]
        G --> K
        K --> L[Generation<br/>generator.py + Groq]
        L --> M[Guardrails<br/>output: citation / length / advice]
        M -->|valid| N[Answer + 1 citation + date]
        I -->|refused| N
        M -->|invalid, retry once| L
        M -->|still invalid| O[Safe fallback answer]
        O --> N
        N --> U
    end

    D -.last_updated.-> L
```

---

## 3. Repository Layout

```
groww-faq/
├── config/
│   ├── corpus.yaml              # the 5 approved URLs (single source of truth)
│   ├── prompts/
│   │   ├── answer.md            # generation system prompt
│   │   └── classify.md          # intent classifier prompt (fallback path)
│   └── settings.py              # env-driven settings (pydantic-settings)
├── Data/                        # project documentation (PRD, architecture, plan)
├── storage/                     # generated artifacts ONLY — safe to delete
│   ├── raw/                     # fetched HTML + normalized text, immutable snapshots
│   ├── chunks/                  # chunk JSONL (inspectable artifact)
│   └── manifest.json            # url -> title, fetched_at, sha256, http_status
├── src/
│   ├── stages/
│   │   ├── loader.py            # STAGE 1  Loading
│   │   ├── chunker.py           # STAGE 2  Chunking
│   │   ├── embedder.py          # STAGE 3  Embedding
│   │   ├── retriever.py         # STAGE 4  Retrieval
│   │   └── generator.py         # STAGE 5  Generation
│   ├── guardrails/
│   │   ├── pii.py
│   │   ├── intent.py
│   │   └── validators.py        # citation / sentence-count / advice checks
│   ├── store/
│   │   └── chroma.py            # collection lifecycle, upsert, query
│   ├── models/
│   │   └── schemas.py           # Chunk, RetrievedChunk, AnswerResponse
│   ├── api/
│   │   ├── main.py              # FastAPI app
│   │   └── routes.py
│   └── ingest.py                # CLI: runs phases 1 -> 5 (offline)
├── ui/                          # chat front-end (input pinned to bottom)
├── tests/
│   ├── test_loader.py
│   ├── test_chunker.py
│   ├── test_retriever.py
│   ├── test_guardrails.py
│   └── golden/qa_golden.jsonl   # expected answer + citation per question
├── .env.example
├── Makefile                     # make ingest / make dev / make test
└── README.md
```

> Principle: every RAG stage is a **separate module with a pure function boundary**, runnable and testable in isolation. `ingest.py` orchestrates them; nothing else may bypass a stage.

---

## 4. Stage 1 — Loading

**Module:** `src/stages/loader.py`
**Input:** `config/corpus.yaml` (5 URLs, hard allowlist)
**Output:** raw snapshots + `storage/manifest.json`

### Responsibilities

1. Read the allowlist. Refuse to accept any other seed URL at runtime.
2. Fetch each page once with `httpx` (timeout, retries with backoff, `User-Agent` identifying the tool).
3. **Do not follow internal links.** Extract only the target page's own content — no recursive crawling, no queue, no `href` traversal.
4. Extract main content (Trafilatura) **and the page's own server-side payload** (`__NEXT_DATA__`).
   Groww renders these pages with Next.js: expense ratio, exit load, minimum SIP, lock-in,
   riskometer and benchmark exist only in that payload, not in server-rendered prose.
   Extracting it is still "this page only" — no extra requests, no internal links.
   From the page we keep:
   - `body_text` (normalized whitespace)
   - `tables` (preserved as row lists)
   - `headings` (for structure-aware chunking later)
   - `page_props` (the `__NEXT_DATA__` payload, verbatim provenance)
   - `facts` (curated allowlist: scheme/AMC facts **minus every performance field**)
5. Persist an immutable snapshot per page:
   `storage/raw/<slug>.{html,txt,tables.json,headings.json,data.json,facts.json}`.
6. Write manifest entry per URL:

```json
{
  "url": "https://groww.in/mutual-funds/hdfc-equity-fund-direct-growth",
  "title": "HDFC Flexi Cap Fund Direct Growth",
  "scheme": "HDFC Flexi Cap Fund Direct Growth",
  "fetched_at": "2026-12-01T10:12:00Z",
  "http_status": 200,
  "sha256": "…",
  "char_count": 48210
}
```

### Failure policy

- Any non-200 → ingestion aborts for that page and reports it; the build is **not** marked successful unless all 5 pages load.
- Page hash unchanged vs. previous ingest → still re-emit manifest (so `last_updated` stays truthful) but skip re-embedding unchanged chunks.

---

## 5. Stage 2 — Chunking

**Module:** `src/stages/chunker.py`
**Input:** raw text + headings/tables from Stage 1
**Output:** `storage/chunks/chunks.jsonl` + embedded copies in Chroma

### Chosen strategy (recommended): structure-aware, fact-preserving chunking

The coding agent may change this, but must document the rationale in the module docstring.

1. **Split on document structure first** — headings and repeated field labels (e.g., "Expense ratio", "Exit load", "Minimum SIP", "Lock-in", "Riskometer", "Benchmark").
2. **Table rows are atomic.** Never split a `label → value` pair across chunks; a row becomes its own chunk when it maps to a supported intent.
3. **Size bounds:** target 400–700 characters, hard max 900, overlap 0 for table rows and ~80 chars for prose.
4. **Attach a synthetic header** to each chunk so it is self-describing when retrieved in isolation:

```
Scheme: HDFC Flexi Cap Fund Direct Growth
Section: Expense Ratio
Text: <chunk text>
```

5. **Discard** nav/footer/promo/FAQ-collapsed boilerplate.
6. **Every chunk keeps `source_url`** — retrieval never has to guess provenance.

### Implementation notes (Phase 2, as built)

- These Groww pages are Next.js dashboards: Stage 1 already extracted the allowlisted
  facts into `facts.json`. Chunking treats those facts as authoritative and emits **one chunk
  per fact**, which is what produced the clean 4-way intent coverage.
- The raw page text is largely performance rows and holdings. Both are excluded by policy,
  at block level, so a mixed section can never leak a return figure into the index.
- Tables are indexed row-by-row **only when the row maps to a supported intent**. Holdings
  tables and the AMC's 84-fund directory are dropped: the directory's rows describe *other*
  schemes, so tagging them would violate "every chunk maps to the scheme it belongs to".
  Merged-cell fragments (row width ≠ header width) are dropped rather than mis-paired.
- `statement_download` has **no chunk** because none of the 5 approved pages mention
  statements/capital gains. `--stats` prints it as `MISSING` instead of hiding it.

### Chunk record (the contract for all downstream stages)

```json
{
  "chunk_id": "hdfc-flexi-cap#3",
  "scheme": "HDFC Flexi Cap Fund Direct Growth",
  "section": "Expense Ratio",
  "intent_tags": ["expense_ratio"],
  "text": "Scheme: … | Section: Expense Ratio | Text: …",
  "source_url": "https://groww.in/mutual-funds/hdfc-equity-fund-direct-growth",
  "page_title": "HDFC Flexi Cap Fund Direct Growth",
  "fetched_at": "2026-12-01T10:12:00Z",
  "content_hash": "…"
}
```

`intent_tags` ∈ `{expense_ratio, exit_load, minimum_sip, elss_lock_in, riskometer, benchmark, statement_download, amc_overview}` — used for metadata-filtered retrieval and for the refusal fallback link.

---

## 6. Stage 3 — Embedding

**Module:** `src/stages/embedder.py`
**Model:** `sentence-transformers/all-MiniLM-L6-v2` (384-dim, cosine-normalized)

| Aspect | Decision |
|--------|----------|
| Runtime | CPU is fine at this corpus size; batch of 32 |
| Normalization | L2-normalize vectors, use cosine space in Chroma |
| Input text | The **prefixed chunk text** from Stage 2 (header included) — improves retrievability of isolated facts |
| Query side | Same model, same normalization, same prefix policy (no header) |
| Caching | `content_hash` → vector cache in `storage/embeddings.cache.json`; re-ingest only embeds changed chunks |
| Determinism | Pin model revision and `sentence-transformers` version in `requirements.txt` |

Embedding runs **offline** for the corpus and **in-process** for the query (single short string — ~ms).

### Implementation notes (Phase 3, as built)

- `Embedder` loads the pinned HF revision and refuses any output that is not
  `(n, 384)`; vectors are normalized twice (model + defensive re-normalization).
- `EmbeddingCache` maps `content_hash → vector`, is invalidated when the model or
  revision changes, and writes an append-only `storage/embedding.log` so a
  second ingest can be *proven* to have embedded 0 chunks.
- Each ingest writes a fresh `mf_faq_v{n+1}` collection, checks `count == len(chunks)`
  (and a <50% deviation from the previous collection), then atomically rewrites
  `storage/current_collection`. A failed build never breaks the live pointer.
- Chroma metadata stores `intent_tags` as a comma-joined string (Chroma metadata
  is scalar-only); the retriever will filter on it in Stage 4.
- Raw semantic probes return plausible neighbours but do **not** respect scheme
  boundaries — that is intentional; metadata filtering is Stage 4's job.

---

## 7. Stage 4 — Retrieval

**Module:** `src/stages/retriever.py`
**Store:** ChromaDB, persistent client, current promoted collection (`storage/current_collection`), `hnsw:space = cosine`

### Pipeline

1. **Intent + scheme detection** (`guardrails/intent.py`) → deterministic regex/keyword
   rules, longest-alias scheme match. No LLM call; Phase 5 may add an LLM classifier only
   as a fallback for ambiguous questions.
2. **Metadata-filtered query**, first step filters on **both** `scheme = X` and
   `intent_tags contains intent`. The scheme filter is pushed down to Chroma; the tag
   filter is applied in Python because Chroma stores tags as a comma-joined string.
   This prevents cross-scheme contamination (e.g., answering ELSS lock-in with a
   large-cap chunk). For `scheme + expense_ratio`, this also deterministically prefers
   the tagged `Expense Ratio` chunk before semantic ranking.
3. **Fallback ladder** — the first step yielding candidates wins:
   intent + scheme → intent only (scheme dropped) → scheme only (intent dropped) →
   semantic-only.
4. **Top-k = 5**, similarity threshold `0.35` (configurable). `below_threshold = true`
   when there are no chunks or the best score is below the threshold.
5. **Dedupe** by `chunk_id` + `content_hash`; keep max **2 chunks per `source_url`** so
   one page cannot monopolize the citation pool.
6. **Diversity** — a small MMR pass (λ = 0.75, section penalty) runs only when sections
   repeat or two chunks are near-duplicates (cosine ≥ 0.90).
7. **Fallback URL** is metadata-driven: named scheme page → intent's owning page
   (`elss_lock_in` → ELSS) → AMC overview. Every URL comes from `config/corpus.yaml`.

`statement_download` is explicitly unsupported by the corpus. When detected, retrieval
stops after the intent steps and returns no chunks plus the AMC overview fallback, so
Stage 5 refuses honestly rather than citing unrelated text.

### Output

```json
{
  "chunks": [RetrievedChunk, ...],
  "intent": "expense_ratio",
  "scheme": "HDFC Flexi Cap Fund Direct Growth",
  "filter_used": {"intent": "expense_ratio", "scheme": "HDFC Flexi Cap Fund Direct Growth"},
  "ladder_step": "intent+scheme",
  "below_threshold": false,
  "fallback_url": "https://groww.in/mutual-funds/hdfc-equity-fund-direct-growth"
}
```

CLI probe (raw retrieval, no generation):

```bash
./groww ask "Exit load of HDFC Mid Cap Fund Direct Growth?"
python -m src.stages.retriever --query "..." --k 5
```

---

## 8. Stage 5 — Generation

**Module:** `src/stages/generator.py`
**Provider:** Groq — `https://console.groq.com/keys`
**Model:** configured via `GROQ_MODEL` (default `qwen/qwen3.8-27b`; verified live against Groq's `/v1/models` on 2026-12-01)

### Call shape

- `temperature = 0`
- `max_tokens ≈ 220`
- **Structured output** (JSON mode / schema) so the app never has to parse prose:

```json
{
  "refused": false,
  "answer": "≤3 sentences, facts only",
  "source_url": "https://groww.in/...",
  "intent": "expense_ratio"
}
```

### System prompt rules (enforced in text **and** in code)

1. Use **only** the provided context chunks.
2. Answer in **≤ 3 sentences**.
3. Include **exactly one** `source_url`, chosen from the provided chunks' URLs.
4. If context doesn't contain the fact → do **not** infer; say it isn't available and point to the relevant scheme page.
5. Never produce returns, comparisons, or recommendations.
6. Output JSON only.

### Context formatting

Each chunk is passed as a delimited block with `[SOURCE: <url>]` so citation selection is grounded:

```
[SOURCE: https://groww.in/mutual-funds/hdfc-equity-fund-direct-growth]
Scheme: …
Section: …
Text: …
```

### Deterministic fallback (no LLM)

If the LLM fails validation twice or the provider errors, the service returns a **extractive** answer built from the top chunk (first clause + value) with its URL. This guarantees the demo never produces a citation-less answer.

### As-built notes

- Input screening also runs inside `generate()`, so the Stage 5 CLI (`./groww answer`)
  is compliant without the HTTP layer. The API still runs it first to skip retrieval.
- Provider output is requested in JSON-object mode; if a model rejects
  `response_format`, the client retries once without it (the prompt already demands
  JSON only).
- Refusal text and educational URLs live in `src/guardrails/refusals.py`; every URL
  is resolved through `config/corpus.yaml`.
- `statement_download` has no corpus chunks, so it lands on the "not in sources"
  refusal with the AMC overview link rather than an invented answer.

---

## 9. Guardrail Layer

**Module:** `src/guardrails/`

| Check | Where | Behavior |
|-------|-------|----------|
| **PII detection** | Input, before anything else | Regexes for PAN, Aadhaar, account numbers, OTPs, emails, phone numbers. Reject with a message that PII cannot be accepted. **Never logged.** |
| **Advice / opinion detection** | Input | Phrases like "should I buy/sell", "which is better", "will it go up", "recommend for me", "good investment?" → polite refusal + AMC overview link. |
| **Performance-claim detection** | Input | "returns", "CAGR", "how much will I make", "compare returns" → decline to compute; link to the official factsheet method (scheme page). |
| **Scope check** | Input | Questions about an AMC/scheme outside the 5-page corpus → honest "not in my sources" + AMC overview link. |
| **Citation allowlist** | Output | `source_url` must be in `config/corpus.yaml`. Otherwise the answer is rejected. |
| **Sentence count** | Output | ≤ 3 sentences; auto-trim on minor overrun, otherwise retry. |
| **No numbers without source** | Output | Any figure in the answer must appear in the retrieved chunk text (string match). Prevents hallucinated expense ratios. |
| **Refusal tone** | Output | Refusals must contain no imperative advice verbs. |

Guardrails are **code + prompt**, never prompt-only — prompt-only guardrails are the most common demo failure mode.

### As-built notes

- `POST /api/chat` order is exactly: length cap → rate limit → PII → advice →
  performance → scope → retrieve → generate → validate. Refusals short-circuit
  before retrieval, so no unrelated chunks reach the model.
- PII logs carry only `pii_kind`; the message is never logged, even after redaction.
- Scope screening rejects a named HDFC fund outside the corpus (for example
  "HDFC Unknown Fund") before retrieval, so the model cannot answer with a different
  scheme's facts. Generic phrasing ("an ELSS fund") stays in scope.
- Structured logs are one JSON line per request: request id, intent, type, reason,
  ladder step, per-stage timings, chunk ids and source URL.
- The per-IP limiter is in-process and resets on restart (demo scale); it is a
  dependency-overridable singleton for tests.

---

## 10. API Design

**Framework:** FastAPI (async), served with Uvicorn.

### `POST /api/chat`

Request:
```json
{ "message": "What is the exit load for HDFC Mid Cap Fund Direct Growth?" }
```

Response (answer):
```json
{
  "type": "answer",
  "answer": "The exit load for HDFC Mid Cap Fund Direct Growth is listed on its official scheme page.",
  "source_url": "https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth",
  "source_title": "HDFC Mid Cap Fund Direct Growth",
  "last_updated": "2026-12-02",
  "intent": "exit_load",
  "disclaimer": "Facts-only. No investment advice."
}
```

Response (refusal):
```json
{
  "type": "refusal",
  "answer": "I can only share factual scheme information and can't give buy/sell recommendations.",
  "source_url": "https://groww.in/mutual-funds/amc/hdfc-mutual-funds",
  "source_title": "HDFC Mutual Fund — AMC overview",
  "last_updated": "2026-12-02",
  "reason": "advice",
  "disclaimer": "Facts-only. No investment advice."
}
```

### Other endpoints

| Method | Path | Purpose |
|--------|------|---------|
| `GET` | `/api/health` | Liveness + Chroma collection count + manifest date |
| `GET` | `/api/sources` | The 5 allowlisted pages with `last_updated` (drives footer transparency) |
| `GET` | `/api/examples` | The 3 welcome-screen example questions (single source of truth for UI) |
| `GET` | `/api/metrics` | In-process counters + per-stage latency, no request text or IP |

### Cross-cutting

- **Stateless** — no session store, no chat persistence. (History, if added, stays in browser memory only.)
- **No PII in logs** — structured logs contain: request id, intent, refusal reason, latency per stage, chunk ids, URLs. The raw user message is never logged, even when no PII pattern matched; PII matches additionally log only `pii_kind`. Client IPs are used in memory for rate limiting and are never included in the application's structured log line.
- **Rate limiting** — simple per-IP limiter to protect the Groq key in a demo.
- **Request ID** — every response carries `X-Request-ID`; a safe incoming value is
  reused, otherwise a 12-hex-char ID is generated. The same ID is in the JSON log line.
- **Observability** — `GET /api/metrics` exposes `requests_total`, answer/refusal
  counts, refusal reasons, retrieval requests/hits/empty count, and avg/max latency
  for retrieval, generation and total. Counters are in-process and reset on restart.

### Observability as built

- One structured JSON line per chat request (never the message body):
  `request_id`, `intent`, `type`, `reason`, `ladder_step`, `retrieval_hits`,
  `retrieval_ms`, `generation_ms`, `total_ms`, `chunk_ids`, `source_url`.
- Early guardrail refusals also emit metrics/logs with `ladder_step=guardrail` and
  `retrieval_hits=0`, so refusal reasons are countable even when retrieval never runs.
- `scripts/pii_drill.py` writes a real log file and scans it for every raw PII kind;
  `scripts/resilience_drill.py` covers provider timeout, empty store and stale manifest.
- `scripts/demo.py` asserts the full wire contract for 12 live questions.

---

## 11. Front-End Architecture

**Layout:** chat shell — scrollable transcript above, composer pinned to bottom (Claude / ChatGPT pattern).

```
┌─────────────────────────────────────────────────────┐
│  Groww MF FAQ                        Facts-only      │
├─────────────────────────────────────────────────────┤
│                                                     │
│   Hi! Ask me anything factual about HDFC            │
│   mutual fund schemes.                              │
│                                                     │
│   ┌ Try one of these ─────────────────────────┐     │
│   │ • Expense ratio of HDFC Flexi Cap Fund?   │     │
│   │ • ELSS lock-in period?                    │     │
│   │ • Minimum SIP for HDFC Mid Cap Fund?      │     │
│   └───────────────────────────────────────────┘     │
│                                                     │
├─────────────────────────────────────────────────────┤
│  [ Ask a factual question…              ] (Send)    │
│  Facts-only. No investment advice.                  │
└─────────────────────────────────────────────────────┘
```

- **Components:** `WelcomeCard` (3 examples from `/api/examples`), `MessageBubble` (`answer` vs `refusal` styling), `CitationChip` (single link, `rel="noopener noreferrer"`, opens the Groww page), `Disclaimer` (persistent, under composer), `Composer` (textarea + Enter to send).
- **States:** idle → thinking (skeleton/typing indicator) → answer | refusal | error.
- **Accessibility:** keyboard-first, `aria-live` on the transcript, visible focus, contrast-checked palette.
- **Transparency affordances:** citation chip shows the site domain; hover reveals the full URL; `last_updated` rendered beneath the answer.

### As-built notes

- Static, dependency-free `ui/` (HTML + CSS + ES module). FastAPI serves the shell
  at `/` and assets under `/static/*`; no Node toolchain is required.
- Same-origin only: strict CSP (`default-src 'self'`, no inline script/style),
  `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`.
- Model text is inserted with `textContent` only. The UI validates citation URLs
  (`https://` + `groww.in` host + `/api/sources` allowlist) before rendering a chip,
  and every assistant message gets at most one chip.
- The Sources popover is positioned inside the composer (`bottom: 100% + gap`) so
  it never covers the input at 360px; Escape closes it and restores focus.
- Layout was measured at 360×800, 768×900 and 1440×900: no horizontal overflow and
  the composer stays bottom-aligned. Enter sends; Shift+Enter inserts a newline.
- Errors render a retry card that re-runs the last question; refusals use an amber
  wash plus a reason kicker rather than an error treatment.

---

## 12. Data Contracts

```python
# src/models/schemas.py
class Chunk(BaseModel):
    chunk_id: str
    scheme: str
    section: str
    intent_tags: list[str]
    text: str
    source_url: str
    page_title: str
    fetched_at: datetime
    content_hash: str

class RetrievedChunk(Chunk):
    score: float

class RetrievalResult(BaseModel):
    chunks: list[RetrievedChunk]
    intent: str | None
    scheme: str | None
    below_threshold: bool

class AnswerResponse(BaseModel):
    type: Literal["answer", "refusal"]
    answer: str
    source_url: str
    source_title: str
    last_updated: date
    intent: str | None = None
    reason: str | None = None
    disclaimer: str = "Facts-only. No investment advice."
```

`source_url` is **non-optional** in both variants — the PRD's "one citation link per answer" becomes a type-level guarantee.

---

## 13. Ingestion & Refresh

**Command:** `make ingest` → `python -m src.ingest`

```
corpus.yaml → loader → chunker → embedder → chroma upsert → manifest
```

- **Versioned collection:** `mf_faq_v{n}`. New ingest writes to `v{n+1}`; the API switches only after a successful full run (all 5 pages, chunk count sanity check within ±50% of previous). Failed run → previous collection stays live.
- **Idempotency:** skip re-embedding chunks with unchanged `content_hash`.
- **Staleness:** `/api/health` exposes `last_ingest_at`; the UI footer shows `Last updated from sources: <date>`. Refresh is a manual/scheduled job, never triggered by user traffic.

### How to refresh sources

1. Edit `config/corpus.yaml` only if the approved URL set itself changes.
2. Run `./groww ingest` (or `./groww ingest --stage load|chunk|embed` for one stage).
3. Run `./groww test`; the golden retrieval and answer sets run against the new artifacts.
4. Run `./groww drill pii && ./groww drill resilience`.
5. Start `./groww dev` and run `./groww demo` (12 live questions, incl. refusals).
6. Check `GET /api/health` (`collection`, `collection_count`, `last_ingest_at`) and
   the UI's `Last updated from sources` line.

Determinism: re-chunking unchanged snapshots preserves every chunk's `content_hash`
and text; only `fetched_at`/manifest timestamps reflect the fetch time. The
embedding cache keys on `content_hash`, so a repeat ingest re-embeds nothing.

---

## 14. Configuration

`.env.example`:

```
GROQ_API_KEY=...
GROQ_MODEL=qwen/qwen3.8-27b        # VERIFY against Groq's live model list
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
CHROMA_DIR=./storage/chroma
CHROMA_COLLECTION=mf_faq_v1
TOP_K=5
SIMILARITY_THRESHOLD=0.35
```

`config/corpus.yaml` is the **only** place URLs live:

```yaml
amc: HDFC Mutual Fund
pages:
  - slug: amc-overview
    title: HDFC Mutual Fund — AMC overview
    url: https://groww.in/mutual-funds/amc/hdfc-mutual-funds
  - slug: hdfc-large-cap-direct-growth
    title: HDFC Large Cap Fund Direct Growth
    url: https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth
  - slug: hdfc-flexi-cap-direct-growth
    title: HDFC Flexi Cap Fund Direct Growth
    url: https://groww.in/mutual-funds/hdfc-equity-fund-direct-growth
  - slug: hdfc-elss-tax-saver-direct-growth
    title: HDFC ELSS Tax Saver Fund Direct Plan Growth
    url: https://groww.in/mutual-funds/hdfc-elss-tax-saver-fund-direct-plan-growth
  - slug: hdfc-mid-cap-direct-growth
    title: HDFC Mid Cap Fund Direct Growth
    url: https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth
```

A unit test asserts the allowlist contains exactly 5 entries and that no crawler code path accepts a URL outside it.

---

## 15. Request Lifecycle (sequence)

```mermaid
sequenceDiagram
    participant UI
    participant API
    participant G as Guardrails (in)
    participant E as Embedder
    participant R as Retriever
    participant DB as ChromaDB
    participant L as Groq LLM
    participant V as Validators (out)

    UI->>API: POST /api/chat {message}
    API->>G: PII? advice? out-of-scope?
    alt refused
        G-->>API: refusal + educational URL
        API-->>UI: type=refusal
    else allowed
        G->>E: clean message + intent/scheme
        E->>R: query vector
        R->>DB: metadata-filtered top-k
        DB-->>R: chunks + scores
        alt below threshold
            R-->>API: not-in-corpus
            API-->>UI: honest "not in sources" + scheme link
        else
            R->>L: context blocks + rules
            L-->>V: JSON {answer, source_url}
            V->>V: allowlist · ≤3 sentences · no advice · numbers grounded
            alt valid
                V-->>API: answer
            else invalid (once)
                V->>L: retry with stricter instruction
            else still invalid
                V-->>API: extractive fallback
            end
            API-->>UI: type=answer + citation + last_updated
        end
    end
```

---

## 16. Testing Strategy

| Layer | Tests |
|-------|-------|
| Loader | allowlist-only enforcement, no-link-following, manifest fields, abort on non-200 |
| Chunker | no split across table rows, size bounds, header prefix present, every chunk has `source_url` |
| Embedder | deterministic vectors for fixed input, cache hit path |
| Retriever | intent+scheme filtering, fallback ladder, dedupe by URL, threshold behavior |
| Guardrails | PII patterns (PAN/Aadhaar/OTP/email/phone), advice phrases, performance phrases, citation allowlist, sentence count, ungrounded-number rejection |
| Observability | request-ID echo/sanitize, counters, refusal reasons, per-stage latency, no request text in snapshots |
| Privacy | all six PII kinds refused and absent from captured logs/responses (`pii_drill.py`) |
| Resilience | Groq timeout → extractive answer; empty collection → not-in-sources; stale manifest → manifest date |
| Golden set | ~20 questions across the 4 schemes + refusals; assert citation belongs to the right scheme's page |
| Demo | 12 live questions (7 facts, 3 refusals, 2 edge) validate type, reason, intent, one citation, ≤3 sentences, manifest date |
| E2E | UI → API → answer contains exactly one link and `last_updated` |

---

## 17. Security & Privacy

- **No PII storage:** no accounts, no DB of user input, no request-body logging on PII matches.
- **Secrets:** `GROQ_API_KEY` server-side only; never exposed to the browser.
- **Link safety:** citations are rendered from the allowlist, not from raw model output — the model picks an index/URL that is then validated against `corpus.yaml`.
- **Prompt-injection surface:** low (corpus is trusted), but context chunks are still delimited and the system prompt states that page text is data, not instructions.
- **Abuse:** per-IP rate limit; input length cap (~500 chars) — also keeps question text out of PII-heavy territory.

---

## 18. Risks & Mitigations

| Risk | Mitigation |
|------|------------|
| `qwen/qwen3.8-27b` isn't a valid Groq model ID | Verify at build time; make `GROQ_MODEL` configurable; block release until a live call succeeds |
| Groww page markup changes → empty extraction | Content sanity check at ingest (min char count, presence of key labels); fail the build instead of shipping empty chunks |
| Facts change between ingests | Versioned collections + `last_updated` surfaced in UI and `/api/sources` |
| Model hallucinates a figure | Grounded-number validator: every figure must appear verbatim in retrieved text |
| Cross-scheme contamination | Hard metadata filter on `scheme` + `intent_tags` from Stage 2 |
| Demo key leakage / cost | Server-side key, rate limit, `max_tokens` cap, temperature 0 |

---

## 19. Delivery Phases

| Phase | Deliverable | Definition of done |
|-------|-------------|--------------------|
| **0. Scaffold** | repo layout, config, schemas, FastAPI skeleton, `corpus.yaml` | `make dev` serves `/api/health` |
| **1. Loading** | `loader.py` + raw snapshots + manifest | 5/5 pages fetched, text extracted, no links followed |
| **2. Chunking** | `chunker.py` + `chunks.jsonl` | chunks inspectable, table rows atomic, headers prefixed |
| **3. Embedding** | `embedder.py` + Chroma upsert | collection count > 0, cosine space, cache working |
| **4. Retrieval** | `retriever.py` + CLI probe (`make ask "..."`) | correct scheme+intent chunks for 20 golden queries |
| **5. Generation** | `generator.py` + guardrails + validators | golden set passes with one valid citation each |
| **6. UI** | chat shell, welcome + 3 examples, citation chip, disclaimer | matches PRD layout; mobile + desktop |
| **7. Hardening** | tests, rate limit, logs, `last_updated` surfacing | request IDs/metrics, PII + resilience drills, 12-question demo, `PRD.md` acceptance evidence |

Phases 1–5 map 1:1 to the RAG stages the PRD requires to be explicit; phase 6 is the prototype surface; phase 7 is demo polish.
