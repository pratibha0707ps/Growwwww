# Implementation Plan — Groww Mutual Fund FAQ Assistant

**Source of truth:** `architecture.md` (and `PRD.md` behind it)
**Execution model:** strict phase-by-phase. A phase closes only when its **Exit Gate** passes; later phases must not start early.

```
Phase 0 → Phase 1 → Phase 2 → Phase 3 → Phase 4 → Phase 5 → Phase 6 → Phase 7
Scaffold   Loading    Chunking   Embedding  Retrieval  Generation  UI         Hardening
           └──────── Stage 1 ───┴ Stage 2 ──┴ Stage 3 ──┴ Stage 4 ──┴ Stage 5 ┘
```

Each of Phases 1–5 is exactly one RAG stage, per the PRD requirement that every stage be explicitly identifiable.

---

## 0. Working Agreements

| Rule | Why |
|------|-----|
| `config/corpus.yaml` is the **only** place URLs live | Single point of enforcement for "public sources only" |
| One module per RAG stage, pure function boundaries | Stages must be runnable and testable in isolation |
| No phase may read `storage/raw/` directly except its own stage | Prevents shortcutting Chunking/Embedding |
| Every phase ships a CLI probe | You must be able to see the artifact, not just trust it |
| Every phase ships tests | Gates are automated, not vibes |
| `source_url` non-optional on every artifact | Citations are structural, not best-effort |

**Local runner:** this machine has no Xcode CLT, so `make` cannot execute. Every
`make <target>` below has an identical `./groww <target>` equivalent; use `./groww`.
The Makefile remains for CI and machines with CLT.

**Branching:** `phase-0/scaffold`, `phase-1/loading`, … one PR per phase.
**Commit convention:** `feat(loader): fetch allowlisted corpus`, `test(chunker): table rows stay atomic`.

---

## Phase 0 — Scaffold

**Goal:** empty-but-runnable skeleton with config, schemas, and a health endpoint.
**Depends on:** nothing.

### Tasks

1. **Verify the Groq model ID (blocking).**
   ```bash
   python - <<'PY'
   import os, requests
   r = requests.get("https://api.groq.com/openai/v1/models",
                    headers={"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"}, timeout=20)
   print(sorted(m["id"] for m in r.json()["data"]))
   PY
   ```
   Confirm `qwen/qwen3.8-27b` exists. If not, pick the closest live Qwen model and record the change in `PRD.md` §Open Questions. **Do not proceed with a guessed ID.**

2. Create the tree exactly as `architecture.md` §3 specifies (empty `__init__.py` in each package).

3. `requirements.txt`:
   ```
   fastapi
   uvicorn[standard]
   pydantic>=2
   pydantic-settings
   httpx
   trafilatura          # main-content extraction
   beautifulsoup4
   lxml
   sentence-transformers==<pin>
   chromadb
   python-frontmatter   # prompts as .md
   pytest
   pytest-asyncio
   ruff
   ```

4. `config/settings.py` — pydantic-settings reading `.env`:
   ```python
   class Settings(BaseSettings):
       groq_api_key: SecretStr
       groq_model: str
       embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
       chroma_dir: Path = Path("./storage/chroma")
       chroma_collection: str = "mf_faq_v1"
       top_k: int = 5
       similarity_threshold: float = 0.35
   ```

5. `config/corpus.yaml` — copy verbatim from `architecture.md` §14 (5 pages, slugs, titles, URLs).

6. `src/models/schemas.py` — copy the Pydantic models from `architecture.md` §12.

7. `src/api/main.py` — app + `GET /api/health` returning `{status, collection_count, last_ingest_at}` (stubbed to `null`/0 until Phase 3).

8. `Makefile` targets: `install`, `dev`, `ingest`, `ask`, `test`, `lint`.

9. `README.md` — how to run, the 5 sources, the facts-only disclaimer.

### Exit Gate

- [x] Groq model ID verified against live `/v1/models` and recorded — `qwen/qwen3.8-27b` is live (confirmed 2026-12-01)
- [x] `./groww dev` serves `GET /api/health` → 200 (verified: `corpus_pages=5`, `collection_count=0`)
- [x] `./groww lint` clean (ruff, 0 findings)
- [x] `config/corpus.yaml` contains exactly 5 URLs (test: `test_corpus_allowlist_size`)
- [x] No URL string appears anywhere in `src/` other than as a lookup into `corpus.yaml`
      (test: `test_no_source_url_literals_outside_corpus_yaml` — caught a hard-coded prefix during build, moved into YAML)

---

## Phase 1 — Loading (Stage 1)

**Goal:** fetch the 5 approved pages, persist immutable snapshots, emit a manifest. **No link following.**
**Depends on:** Phase 0.

### Tasks

1. `src/stages/loader.py`:
   ```python
   def load_page(entry: PageEntry) -> RawPage:      # httpx, retries=3, backoff, UA header
   def extract_content(html: str) -> ExtractedPage  # trafilatura body + bs4 tables + headings
   def load_corpus() -> Manifest                    # iterate corpus.yaml, write storage/raw + manifest.json
   ```
   Hard rules in code:
   - The function accepts a `PageEntry` object only — no raw URL parameter exists in the public API.
   - No `httpx` client is ever handed to a crawler/queue module; there is no `follow_links()` anywhere in the repo.
   - `extract_content` returns heading list + table rows + body text; it must **not** resolve `href`s.

2. Persist per page: `storage/raw/<slug>.html` (verbatim), `<slug>.txt` (normalized text),
   `<slug>.tables.json`, `<slug>.headings.json`, plus — because Groww serves these pages as
   Next.js and the facts live in the page's own `__NEXT_DATA__` payload — `<slug>.data.json`
   (that payload, verbatim provenance) and `<slug>.facts.json` (curated, allowlisted facts).

   `facts.json` excludes every performance field (returns, CAGR, stats, peer comparison) so
   performance data can never enter the index.

3. `storage/manifest.json` with the fields in `architecture.md` §4 (url, title, scheme, kind,
   fetched_at, http_status, sha256, char_count, intents_covered).

4. Sanity assertions before writing the manifest:
   - HTTP 200 for all 5 (any failure → non-zero exit, build marked failed)
   - `char_count >= 1500` per page
   - embedded page data present on every page
   - scheme pages: `scheme_name`, `expense_ratio`, `exit_load`, `min_sip_investment`,
     `benchmark`, `riskometer` all populated, ≥4 intents covered
   - AMC page: `amc_name` + a non-empty fund list

5. CLI probe: `./groww ingest --dry-run` prints `slug | status | chars | tables | intents`.

### Exit Gate

- [x] 5/5 snapshots exist in `storage/raw/` (html, txt, tables, headings, data, facts)
- [x] `manifest.json` has exactly 5 entries, all `http_status == 200`
- [x] `grep -R "follow_links\|crawl" src/` → no hits (enforced by `test_loader_never_resolves_links`)
- [x] `test_loader.py`: allowlist enforcement, non-200 abort, missing-facts rejection, no-link resolution
- [x] Facts verified live: expense ratio, exit load, min SIP, ELSS lock-in (3 years), riskometer, benchmark
- [x] **Resolved:** `statement_download` is not covered by any of the 5 pages. Corpus stays
      pinned to the 5 approved URLs (hard constraint), so this becomes an explicit refusal with
      the AMC source link in Phase 5 — not fabricated.

---

## Phase 2 — Chunking (Stage 2)

**Goal:** turn raw pages into fact-preserving, self-describing chunks with provenance and intent tags.
**Depends on:** Phase 1.

### Tasks

1. `src/stages/chunker.py`:
   ```python
   def split_by_structure(page: ExtractedPage) -> list[Section]
   def chunk_section(section: Section) -> list[Chunk]      # 400–700 chars, max 900
   def tag_intent(chunk: Chunk) -> list[str]
   def build_chunks(manifest: Manifest) -> list[Chunk]
   ```
2. Implement the strategy from `architecture.md` §5:
   - Structure-first split (headings + repeated field labels).
   - **Facts-first:** every allowlisted fact from `<slug>.facts.json` becomes its own
     chunk, so a fact can never be diluted by surrounding prose.
   - **Table rows atomic** — a `label → value` row never splits. Overlap 0 for rows, ~80 chars for prose.
   - Only rows that map to a supported intent are indexed. Holdings tables, the 84-fund
     directory, and performance tables are excluded (the directory rows would also be
     mis-attributed to the page's own scheme).
   - Prefix every chunk with `Scheme: …\nSection: …\nText: …`.
   - Drop nav/footer/promo/accordion boilerplate and table-soup prose.
   - Attach `source_url`, `page_title`, `fetched_at`, `content_hash`, `intent_tags`.
3. Intent tagger: keyword map → `{expense_ratio, exit_load, minimum_sip, elss_lock_in, riskometer, benchmark, statement_download, amc_overview}`. Unmatched chunks stay retrievable but untagged.
4. Validate before writing: every `source_url` allowlisted, unique ids, non-empty text,
   ≤900 chars, known intent tags, self-describing header. Invalid output is never written.
5. Write `storage/chunks/chunks.jsonl`.
6. CLI probe: `./groww ingest --stage chunk` (or `python -m src.stages.chunker --stats`) prints
   count per scheme and per intent with min/avg/max length; `--inspect <chunk_id>` prints one chunk.

### Exit Gate

- [x] Every chunk has a non-empty `source_url` that exists in `corpus.yaml` (enforced by `validate_chunks`)
- [x] 6 of 7 fact intents have ≥ 1 chunk (expense, exit load, min SIP, lock-in, riskometer, benchmark, AMC)
- [ ] **Blocked (by design):** `statement_download` has 0 chunks — none of the 5 approved pages
      mention statements or capital gains. Corpus is pinned to 5 URLs, so Phase 5 must refuse
      honestly and link the AMC page. `--stats` reports the gap rather than hiding it.
- [x] No chunk exceeds 900 chars (max observed: 899); no table row is split (test on a known row)
- [x] Every intent-tagged chunk maps to the scheme it actually belongs to (manual spot-check: all 4
      scheme-level facts point at their own `source_url`; AMC chunks point at the AMC page)
- [x] `test_chunker.py` green (24 tests) — intent→scheme mapping, performance exclusion,
      directory/holdings exclusion, merged-cell fragment rejection, atomic rows, size bounds

---

## Phase 3 — Embedding (Stage 3)

**Goal:** embed chunks with `all-MiniLM-L6-v2` and upsert into a versioned Chroma collection.
**Depends on:** Phase 2.

### Tasks

1. `src/stages/embedder.py`:
   ```python
   class Embedder:
       def __init__(self, model_name: str)
       def encode(self, texts: list[str]) -> np.ndarray   # L2-normalized, batch=32
   ```
   Pin model revision; assert output dim == 384.

2. `src/store/chroma.py`:
   ```python
   def get_collection(name: str, fresh: bool = False) -> Collection   # hnsw:space=cosine
   def upsert_chunks(col: Collection, chunks: list[Chunk], vectors: np.ndarray)
   ```
   Chroma `ids = chunk_id`, `documents = text`, `embeddings = vector`,
   `metadatas = {chunk_id, scheme, section, intent_tags (comma-joined), source_url, page_title, fetched_at, content_hash}`.

3. Vector cache: `storage/embeddings.cache.json` keyed by `content_hash`; unchanged chunks are
   not re-embedded. Audit log: `storage/embedding.log` (one JSON line per run).

4. `src/ingest.py` orchestrator: `load → chunk → embed → upsert`, writing to `mf_faq_v{n+1}`
   then atomically promoting via `storage/current_collection` only on success.

5. Collection sanity check after upsert: `count == len(chunks)`; if previous collection exists
   and `count` deviates > 50%, abort promotion (skipped on first build).

6. CLI probe: `./groww ingest --stage embed` or `python -m src.stages.embedder --probe "..."` (raw Chroma only).

### Exit Gate

- [x] Chroma collection count == chunks.jsonl line count (59 == 59)
- [x] `hnsw:space` is `cosine` (inspected collection metadata)
- [x] Re-running embed stage twice yields **no** re-embedding of unchanged chunks (cache log shows `hits=59, embedded=0`)
- [x] `--probe` returns semantically plausible chunks for 4 manual queries
- [x] `/api/health` reports real `collection_count` via the promoted pointer

---

## Phase 4 — Retrieval (Stage 4)

**Goal:** query → intent → metadata-filtered top-k chunks with a documented fallback ladder.
**Depends on:** Phase 3.

### Tasks

1. `src/guardrails/intent.py`:
   ```python
   def detect_intent(text: str) -> str | None          # regex/keyword first
   def detect_scheme(text: str) -> str | None          # fuzzy match against 4 scheme titles + AMC
   ```
   LLM classifier is a Phase 5 fallback, not a Phase 4 dependency — keep retrieval deterministic here.

2. `src/stages/retriever.py`:
   ```python
   def retrieve(query: str, k: int = 5) -> RetrievalResult
   ```
   Implement exactly:
   - intent + scheme → filter on both
   - fallback ladder: drop scheme → drop intent → semantic-only
   - threshold 0.35 → `below_threshold=True` below it
   - dedupe by `source_url`, max 2 chunks per URL
   - small MMR/diversity pass if near-duplicate sections dominate
   - metadata-driven **educational fallback URL**: map intent → owning scheme page, else AMC overview

3. Selective retrieval for known template questions: for `scheme + expense_ratio`, prefer chunks tagged `expense_ratio` before semantic ranking (deterministic answer quality for the demo's headline questions).

4. CLI probe: `./groww ask "Exit load of HDFC Mid Cap Fund Direct Growth?"` prints resolved intent/scheme, filter used, and top-k with scores + URLs.

### Exit Gate

- [x] Golden retrieval set (`tests/golden/retrieval_golden.jsonl`, 21 queries, all 8 intents, all 5 pages) → correct scheme in top-2 chunks ≥ 90% (21/21 in the real-model test)
- [x] Cross-scheme contamination test: ELSS lock-in query never returns a large-cap chunk at rank 1
- [x] Fallback ladder exercised by a test with an unknown scheme name (drops to intent-only)
- [x] `below_threshold` true for an off-topic query ("Who is the Prime Minister of India?")
- [x] `test_retriever.py` green

### As-built notes

- Intent filtering runs in Python on `intent_tags` because Chroma stores the tag set as a
  comma-joined string; the scheme filter is pushed down to Chroma via `where`.
- Dedupe is by `chunk_id` + `content_hash`, then at most 2 chunks per `source_url`.
- A small MMR pass (λ = 0.75, section penalty) runs only when sections repeat or two
  candidates are near-duplicates (cosine ≥ 0.90).
- `statement_download` has no corpus chunks, so retrieval stops after the intent steps and
  returns an empty result with the AMC overview as `fallback_url`; Stage 5 will refuse
  honestly instead of citing unrelated text.

---

## Phase 5 — Generation (Stage 5) + Guardrails

**Goal:** compliant answers — ≤3 sentences, one allowlisted citation, no advice, no fabricated numbers.
**Depends on:** Phase 4.

### Tasks

1. Prompts (`config/prompts/answer.md`, `classify.md`) capturing `architecture.md` §8 rules 1–6 verbatim.

2. `src/guardrails/`:
   - `pii.py` — PAN (`[A-Z]{5}\d{4}[A-Z]`), Aadhaar (12 digits, spaced/dashed variants), OTP, email, phone; returns `matched_kind` + redacted text. **Never** log the raw match.
   - `intent.py` — add advice / performance / out-of-scope phrase lists (PRD examples: "should I buy/sell", "which is better", "returns", "CAGR", "compare returns").
   - `validators.py`:
     ```python
     def validate_citation(url: str, allowlist: set[str]) -> bool
     def validate_sentence_count(text: str, max_sentences: int = 3) -> bool
     def validate_no_advice(text: str) -> bool
     def validate_grounded_numbers(answer: str, context: str) -> bool
     ```

3. `src/stages/generator.py`:
   ```python
   def generate(query: str, retrieval: RetrievalResult, last_updated: date) -> AnswerResponse
   ```
   - Context blocks formatted with `[SOURCE: <url>]`.
   - Groq call: `temperature=0`, `max_tokens≈220`, JSON-schema response `{refused, answer, source_url, intent}`.
   - On validation failure → **one** stricter retry → then `extractive_fallback()` (first clause of top chunk + its URL + `last_updated`).
   - `below_threshold` → honest "not in my sources" + relevant scheme page, never an LLM guess.

4. `src/api/routes.py`:
   - `POST /api/chat` — order: PII → advice → performance → scope → embed → retrieve → generate → validate → respond. Refusals return `type="refusal"` with the educational URL.
   - `GET /api/sources` — 5 pages + `last_updated` from manifest.
   - `GET /api/examples` — the 3 welcome questions.
   - Input cap 500 chars; per-IP rate limit; structured logs with stage timings and **no** raw PII.

5. Fallback **date** source: `manifest.json` max `fetched_at` → ISO date string.

### Exit Gate

- [x] Golden answer set passes: every answer ≤3 sentences, exactly 1 allowlisted link, `last_updated` present
- [x] "Should I buy HDFC Flexi Cap?" → refusal containing no advice verbs + AMC overview link
- [x] "What returns will I get?" → declines to compute, links the named scheme page (AMC overview when no scheme is named)
- [x] Input containing a fake PAN / email / OTP → rejected, and the value appears in **no** log line
- [x] Ungrounded-number test: model answer containing a figure absent from context is rejected → fallback used
- [x] Off-topic query returns the "not in sources" response, not an LLM answer
- [x] Provider failure (mock Groq 500) → extractive fallback still returns a valid citation

### As-built notes

- `config/prompts/answer.md` + `classify.md` carry rules 1–6 verbatim; Groq runs at
  `temperature=0`, `max_tokens=220`, JSON-object mode with one stricter retry.
- `src/guardrails/pii.py` returns only `matched_kind` + redacted text. `POST /api/chat`
  logs `pii_kind`, never the message; tests assert the fake PAN never appears in logs.
- `src/guardrails/refusals.py` is the single source of refusal text + educational URL.
  Stage 5 runs the same input screening as the API, so `./groww answer` is also compliant.
- `validators.py` checks citation allowlist, sentence count, advice language, URLs in prose,
  and grounded numbers (commas normalised before comparison).
- Scope screening also catches a named HDFC fund outside the five pages (for example
  "HDFC Unknown Fund") before retrieval, so Stage 5 never cites another scheme's facts.
- `POST /api/chat` uses injectable Stage 4/5 dependencies for offline tests; retrieval is
  skipped entirely for PII/advice/performance/scope refusals.
- `GET /api/sources` returns all 5 pages with per-page manifest dates; `GET /api/examples`
  returns the 3 welcome questions from `config/examples.py`.
- Rate limiting is an in-memory sliding window per client IP (60/min by default), and the
  input cap is 500 characters.
- `./groww answer "<question>"` prints the full `AnswerResponse` JSON; `./groww ask` remains
  the raw Stage 4 probe.

---

## Phase 6 — Front-End (Chat UI)

**Goal:** professional, Groww-plausible chat shell. Answers above, composer pinned below.
**Depends on:** Phase 5.

### Tasks

1. Shell layout (`ui/`): transcript region + fixed composer (see `architecture.md` §11 sketch).
2. Components: `WelcomeCard` (welcome line + 3 examples from `/api/examples`), `MessageBubble` (`answer` vs `refusal`), `CitationChip` (single link, `rel="noopener noreferrer"`, domain shown, full URL on hover), `Composer`, `Disclaimer` ("Facts-only. No investment advice.").
3. States: idle → thinking (typing indicator) → answer | refusal | error, with retry affordance on error.
4. Render `last_updated` under each answer; show `/api/sources` in a footer "Sources" popover.
5. A11y: keyboard send (Enter, Shift+Enter newline), `aria-live="polite"` transcript, visible focus, contrast-checked palette, responsive to 360px width.
6. Never render model output as HTML — text nodes only (no `dangerouslySetInnerHTML`).

### Exit Gate

- [x] Welcome state shows exactly 3 examples + the disclaimer string
- [x] Every answer renders exactly one citation chip; link resolves to a `corpus.yaml` URL
- [x] Refusals visually distinct from answers but not alarming
- [x] Composer pinned to bottom at 360px, 768px, 1440px
- [x] Keyboard-only path works end to end
- [x] No console errors; no HTML injection vector

### As-built notes

- `ui/` is dependency-free static HTML/CSS/ES modules. FastAPI serves it at `/`
  (`FileResponse`) and `/static/*` (`StaticFiles`); there is no Node build step.
  `/api/info` keeps the old root metadata after `/` became the UI.
- The shell reuses the Phase 5 answer/refusal contract directly: examples come from
  `/api/examples`, the Sources popover from `/api/sources`, and `last_updated` is
  rendered under every assistant message.
- Citation chips accept only `https://groww.in/...` URLs and, once `/api/sources`
  loads, only URLs in that allowlist. Each assistant message appends at most one
  chip (`rel="noopener noreferrer"`, `target="_blank"`, full URL in `title`).
- All model text is written with `textContent`; `tests/test_ui.py` forbids
  `innerHTML`, `eval`, `document.write`, and friends. A strict CSP allows only
  same-origin scripts/styles, and the app sends `nosniff` / `DENY` headers.
- Measured in Chrome at 360×800, 768×900 and 1440×900: no horizontal overflow,
  composer bottom-aligned in all three, and the Sources popover anchors above the
  composer instead of covering it.
- Keyboard: Enter sends, Shift+Enter inserts a newline, Escape closes Sources and
  returns focus to the trigger, and error retry moves focus to the retry button.
- States are idle → thinking (`aria-busy`, three-dot indicator) → answer | refusal
  | error. Errors keep the last question and offer “Try again”; messages over 500
  characters get an inline hint instead of a request.
- Refusals use an amber wash and a reason kicker (`Personal data not accepted`,
  `Facts only — no advice`, `Returns not provided`, `Outside my sources`,
  `Not in my sources`) while answers stay on white.

---

## Phase 7 — Hardening & Demo Readiness

**Goal:** make the acceptance criteria in `PRD.md` demonstrably true.
**Depends on:** Phase 6.

### Tasks

1. Full test pass: `make test` (unit per stage + guardrails + golden E2E).
2. `make ingest` from scratch on a clean checkout → deterministic artifacts.
3. Observability: request id, per-stage latency, retrieval hits, refusal-reason counters; verify zero PII in logs across a scripted PII test.
4. Resilience drill: mock Groq timeout, empty collection, stale manifest → each degrades gracefully with a citation.
5. Docs: `README` quickstart (≤10 lines), architecture summary, "how to refresh sources".
6. Demo script: 12 questions (7 facts + 3 refusals + 2 edge) with expected answers, ready to run live.
7. Walk `PRD.md` §Acceptance Criteria and tick each item with evidence (command output or test name).

### Exit Gate

- [x] 100% of `PRD.md` acceptance checklist ticked with evidence
- [x] `./groww ingest && ./groww test` green on a fresh clone (`make` mirrors for CI; this machine uses `./groww`)
- [x] Demo script runs end-to-end without a manual fix
- [x] No PII found in any log file produced during the PII drill
- [x] `last_updated` matches the manifest date in the UI

### As-built notes

- **Tests:** `./groww test` → **208 passed** (was 193 before Phase 7).
- **Fresh build:** generated `storage/` artifacts were removed, then
  `./groww ingest` rebuilt from the network: 5/5 pages, 59 chunks, collection
  `mf_faq_v2` with 59 vectors. Chunk text and every `content_hash` matched the
  pre-rebuild artifacts; only `fetched_at`/manifest timestamps changed. A repeat
  embed re-uses the content-hash cache.
- **Observability:** `X-Request-ID` is reused when safe, else generated; one JSON
  log line per chat request; `GET /api/metrics` exposes counts, refusal reasons,
  retrieval hits and per-stage latency. No message text or client IP is logged or
  stored in the metrics snapshot, and PII logs carry only `pii_kind`.
- **PII drill:** `./groww drill pii` → 6/6 kinds refused, `leaks: none`; writes
  `storage/drills/pii.log` then scans it.
- **Resilience drill:** `./groww drill resilience` → 3/3:
  Groq timeout → extractive answer with citation; empty collection → honest
  `not_in_sources` refusal with citation; stale manifest → answer uses the
  manifest date (2025-01-02) rather than the wall clock.
- **Demo:** `./groww demo` against a live API → **12/12 passed** (7 facts,
  3 refusals, 2 edge). `last_updated` was `2026-12-02`, matching
  `/api/health.last_ingest_at`; report in `storage/drills/demo.json`.
- **UI check:** browser run of the live shell rendered
  `Last updated from sources: 2026-12-02`, exactly the manifest date.
- **Docs:** `README.md` has a 9-line quickstart and refresh/drill sections;
  `Data/architecture.md` documents observability, refresh and testing; `PRD.md`
  acceptance items are ticked with a test/command evidence table.
- **Commands:** `./groww demo`, `./groww drill pii`, `./groww drill resilience`;
  Makefile mirrors are `make demo` and `make drill D=pii|resilience`.

---

## 20. Phase Dependency & Effort

| Phase | Stage | Hard dependency | Rough effort |
|-------|-------|-----------------|--------------|
| 0 | Scaffold | — | 0.5 day |
| 1 | Loading | 0 | 0.5–1 day |
| 2 | Chunking | 1 | 1 day |
| 3 | Embedding | 2 | 0.5 day |
| 4 | Retrieval | 3 | 1 day |
| 5 | Generation + Guardrails | 4 | 1.5 days |
| 6 | UI | 5 | 1–1.5 days |
| 7 | Hardening | 6 | 0.5–1 day |

**Total:** ~7–8 working days.

Critical path: **0 → 1 → 2 → 4 → 5 → 6**. Phase 3 is mechanical once chunks are correct; Phase 2 quality is the single biggest determinant of answer quality.

---

## 21. Cross-Phase Invariants (check at every PR)

- [ ] No URL literal outside `config/corpus.yaml` (except tests)
- [ ] No new stage logic in `api/` — routes orchestrate, they don't implement
- [ ] Every new artifact carries `source_url`
- [ ] Every PR adds/updates at least one test
- [ ] No user input persisted anywhere
- [ ] No returns/performance computation, ever
- [ ] `make lint` clean

---

## 22. Rollback & Recovery

| Situation | Recovery |
|-----------|----------|
| Bad ingest (empty/short chunks) | Keep serving previous `mf_faq_v{n}`; fix and re-run; pointer file is the only switch |
| Groww markup change breaks extraction | Loader's label-presence assertion fails the build → previous collection stays live |
| Groq model retired | `GROQ_MODEL` is config; swap ID, re-run golden set, no code change |
| Citation validation failing broadly | Inspect allowlist vs. chunk `source_url`; never widen the allowlist to "fix" it |

---

## 23. First Three Actions

1. Run the Phase 0 model-list probe and lock `GROQ_MODEL`.
2. Create the tree + `corpus.yaml` + `schemas.py`; get `/api/health` responding.
3. Implement `loader.py` and confirm 5/5 snapshots with label-presence assertions passing.

Say the word and I'll start executing Phase 0 in this repo.
