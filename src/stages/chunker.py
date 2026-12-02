"""STAGE 2 — Chunking.

Turns loaded pages into fact-preserving, self-describing chunks with provenance
and intent tags (architecture §5, Implementation.md Phase 2).

Input:  storage/raw/<slug>.{facts,txt,tables,headings}.json + storage/manifest.json
Output: storage/chunks/chunks.jsonl

Rules:
  * Table rows are atomic: a row is never split across chunks.
  * Facts get their own chunk each, so a fact can never be diluted by prose.
  * Every chunk text is prefixed with Scheme / Section headers.
  * Performance data (returns, CAGR, rank tables) is excluded entirely.
  * Every chunk carries its `source_url` from the corpus.

Rationale (deviation from a generic splitter, per architecture §5):
  Groww serves these pages as Next.js dashboards. Their raw text is mostly
  performance rows and holdings, so a naive splitter would (a) leak return
  figures into the index and (b) attach one scheme's text to another scheme.
  Chunking therefore treats Stage 1's allowlisted `facts.json` as authoritative
  and additionally indexes only those prose blocks / table rows that map to a
  supported intent. Holdings tables and the AMC fund directory are dropped.
  `statement_download` yields no chunk because none of the 5 pages covers it;
  `--stats` reports the gap rather than hiding it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from config.corpus import allowed_urls, require_allowed
from src.models.schemas import INTENT_TAGS, Chunk

MAX_CHUNK_CHARS = 900
TARGET_CHUNK_CHARS = 700
MIN_CHUNK_CHARS = 120
PROSE_OVERLAP = 80
MAX_TABLE_ROWS_PER_PAGE = 30

INTENT_ORDER = (
    "expense_ratio",
    "exit_load",
    "minimum_sip",
    "elss_lock_in",
    "riskometer",
    "benchmark",
    "statement_download",
    "amc_overview",
)

# Intent keywords for prose / table chunks (facts carry their intent directly).
INTENT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "expense_ratio": ("expense ratio", "total expense ratio"),
    "exit_load": ("exit load",),
    "minimum_sip": ("minimum sip", "min. sip", "minimum investment", "sip amount"),
    "elss_lock_in": ("lock-in", "lock in", "lockin"),
    "riskometer": ("riskometer", "very high risk", "very low risk"),
    "benchmark": ("benchmark",),
    "statement_download": ("statement", "capital gain", "capital-gain"),
}

# Anything matching this is performance content and must not enter the index.
PERFORMANCE_TOKENS: tuple[str, ...] = (
    "return",
    "cagr",
    "annualised",
    "annualized",
    "rank",
    "category average",
    "historic",
    "would've become",
    "1y",
    "3y",
    "5y",
    "10y",
)

BOILERPLATE_PATTERNS: tuple[str, ...] = (
    "download the app",
    "download groww",
    "open in app",
    "scan qr",
    "follow us",
    "terms and conditions",
    "privacy policy",
    "©",
    "all rights reserved",
    "invest in mutual funds",
    "start investing",
)

FACT_SECTIONS: dict[str, str] = {
    "expense_ratio": "Expense Ratio",
    "base_expense_ratio": "Base Expense Ratio",
    "exit_load": "Exit Load",
    "min_sip_investment": "Minimum SIP",
    "min_investment_amount": "Minimum Investment",
    "lock_in": "Lock-in Period",
    "riskometer": "Riskometer",
    "benchmark": "Benchmark",
    "nav": "NAV",
    "aum": "AUM",
    "fund_manager": "Fund Manager",
    "launch_date": "Launch Date",
    "category": "Category",
    "sub_category": "Category",
    "plan_type": "Plan Type",
    "registrar_agent": "Registrar",
}

FACT_INTENTS: dict[str, str] = {
    "expense_ratio": "expense_ratio",
    "exit_load": "exit_load",
    "min_sip_investment": "minimum_sip",
    "lock_in": "elss_lock_in",
    "riskometer": "riskometer",
    "benchmark": "benchmark",
}


@dataclass(slots=True)
class Section:
    title: str
    blocks: list[str]


@dataclass(slots=True)
class PageSource:
    slug: str
    kind: str
    title: str
    scheme: str
    url: str
    fetched_at: datetime
    facts: dict[str, Any]
    text: str
    tables: list[list[list[str]]]
    headings: list[dict[str, Any]]


# --------------------------------------------------------------------------- #
# Loading artifacts
# --------------------------------------------------------------------------- #


def _read_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def load_pages(raw_dir: Path, manifest_path: Path) -> list[PageSource]:
    manifest = _read_json(manifest_path, {"pages": []})
    pages: list[PageSource] = []

    for entry in manifest.get("pages", []):
        slug = entry["slug"]
        pages.append(
            PageSource(
                slug=slug,
                kind=entry.get("kind", "scheme"),
                title=entry["title"],
                scheme=entry["scheme"],
                url=entry["url"],
                fetched_at=datetime.fromisoformat(entry["fetched_at"].replace("Z", "+00:00")),
                facts=_read_json(raw_dir / f"{slug}.facts.json", {}),
                text=(raw_dir / f"{slug}.txt").read_text(encoding="utf-8"),
                tables=[
                    table["rows"]
                    for table in _read_json(raw_dir / f"{slug}.tables.json", [])
                ],
                headings=_read_json(raw_dir / f"{slug}.headings.json", []),
            )
        )
    return pages


# --------------------------------------------------------------------------- #
# Text helpers
# --------------------------------------------------------------------------- #


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def is_performance_text(text: str) -> bool:
    lowered = text.lower()
    return any(token in lowered for token in PERFORMANCE_TOKENS)


def is_boilerplate(text: str) -> bool:
    lowered = text.lower()
    return any(pattern in lowered for pattern in BOILERPLATE_PATTERNS)


def is_table_soup(text: str) -> bool:
    """True when the block is mostly rendered table rows (`| a | b |`).

    Groww's extracted text includes markdown tables of returns and holdings;
    those must never be indexed as prose.
    """
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return True
    pipe_lines = sum(1 for line in lines if line.startswith("|"))
    return pipe_lines / len(lines) >= 0.3


def tag_intent(text: str) -> list[str]:
    """Keyword-based intent tagging for prose and table chunks."""
    lowered = text.lower()
    return [
        intent
        for intent, needles in INTENT_KEYWORDS.items()
        if any(needle in lowered for needle in needles)
    ]


def prefixed(scheme: str, section: str, body: str) -> str:
    return f"Scheme: {scheme}\nSection: {section}\nText: {body.strip()}"


# --------------------------------------------------------------------------- #
# Structure-aware splitting
# --------------------------------------------------------------------------- #


def split_by_structure(text: str, headings: list[dict[str, Any]]) -> list[Section]:
    """Split the page text at lines that are known headings."""
    heading_lines = {h["text"].strip().lower() for h in headings if h.get("text")}
    sections: list[Section] = []
    current = Section(title="Overview", blocks=[])
    buffer: list[str] = []

    def flush_paragraph() -> None:
        paragraph = " ".join(buffer).strip()
        buffer.clear()
        if paragraph:
            current.blocks.append(paragraph)

    for raw_line in text.split("\n"):
        line = raw_line.strip()
        if not line:
            flush_paragraph()
            continue
        if line.lower() in heading_lines and len(line) < 120:
            flush_paragraph()
            if current.blocks:
                sections.append(current)
            current = Section(title=line, blocks=[])
            continue
        buffer.append(line)
    flush_paragraph()
    if current.blocks:
        sections.append(current)
    return [section for section in sections if section.blocks]


def chunk_section(
    section: Section,
    *,
    scheme: str,
    seq_start: int,
    max_chars: int = TARGET_CHUNK_CHARS,
    overlap: int = PROSE_OVERLAP,
) -> tuple[list[tuple[str, str, int]], int]:
    """Pack section paragraphs into ~max_chars chunks with small overlap.

    The budget is applied to the *rendered* chunk (`Scheme: …\\nSection: …\\nText: …`),
    so the 900-char hard limit also holds after the header is prepended.
    Returns [(text, section_title, next_seq), ...] plus the next sequence number.
    """
    overhead = len(prefixed(scheme, section.title, ""))
    body_budget = max(MIN_CHUNK_CHARS, MAX_CHUNK_CHARS - overhead)
    pack_budget = min(max_chars, body_budget)

    emitted: list[tuple[str, str, int]] = []
    seq = seq_start
    buffer: list[str] = []

    def flush() -> None:
        nonlocal seq, buffer
        body = " ".join(buffer).strip()
        if not body:
            buffer = []
            return
        pieces = [body] if len(body) <= body_budget else hard_split(body, body_budget)
        for piece in pieces:
            emitted.append((prefixed(scheme, section.title, piece), section.title, seq))
            seq += 1
        tail = body[-overlap:].lstrip() if overlap else ""
        buffer = [tail] if len(tail) >= MIN_CHUNK_CHARS // 2 else []

    for block in section.blocks:
        if is_boilerplate(block) or is_table_soup(block) or is_performance_text(block):
            continue
        if len(" ".join(buffer + [block])) <= pack_budget:
            buffer.append(block)
        else:
            flush()
            buffer.append(block)
    flush()

    return emitted, seq


def hard_split(body: str, budget: int | None = None) -> list[str]:
    """Last-resort split for a single oversized paragraph; never splits mid-word."""
    budget = budget or MAX_CHUNK_CHARS
    words = body.split()
    pieces: list[str] = []
    current: list[str] = []
    for word in words:
        candidate = " ".join([*current, word])
        if len(candidate) > budget and current:
            pieces.append(" ".join(current))
            current = [word]
        else:
            current.append(word)
    if current:
        pieces.append(" ".join(current))
    return pieces


# --------------------------------------------------------------------------- #
# Facts -> chunks
# --------------------------------------------------------------------------- #


def _money(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    return f"₹{number:,.2f}".rstrip("0").rstrip(".")


def fact_sentence(scheme: str, key: str, value: Any, facts: dict[str, Any]) -> str | None:
    if value in (None, "", [], {}):
        return None
    if key == "expense_ratio":
        return f"The expense ratio of {scheme} is {value}%."
    if key == "base_expense_ratio":
        return f"The base expense ratio of {scheme} is {value}%."
    if key == "exit_load":
        text = str(value).strip()
        if text.lower() in {"nil", "none", "no exit load"}:
            return f"{scheme} has no exit load (Nil)."
        return f"The exit load for {scheme} is: {text}"
    if key == "min_sip_investment":
        return f"The minimum SIP investment for {scheme} is {_money(value)}."
    if key == "min_investment_amount":
        return f"The minimum lump-sum investment for {scheme} is {_money(value)}."
    if key == "lock_in":
        return f"The lock-in period for {scheme} is {value}."
    if key == "riskometer":
        return f"The riskometer classification for {scheme} is {value} risk."
    if key == "benchmark":
        return f"The benchmark index for {scheme} is {value}."
    if key == "nav":
        nav_date = facts.get("nav_date")
        suffix = f" as of {nav_date}" if nav_date else ""
        return f"The NAV of {scheme}{suffix} is {_money(value)}."
    if key == "aum":
        return f"The assets under management (AUM) of {scheme} are {_money(value)} crore."
    if key == "fund_manager":
        return f"The fund manager of {scheme} is {value}."
    if key == "launch_date":
        return f"{scheme} was launched on {value}."
    if key == "plan_type":
        return f"{scheme} is a {value} plan."
    if key == "registrar_agent":
        return f"The registrar and transfer agent for {scheme} is {value}."
    return None


def build_fact_chunks(page: PageSource, start_seq: int) -> tuple[list[Chunk], int]:
    chunks: list[Chunk] = []
    seq = start_seq
    facts = page.facts
    if facts.get("page_kind") != "scheme":
        return chunks, seq

    for key in FACT_SECTIONS:
        sentence = fact_sentence(page.scheme, key, facts.get(key), facts)
        if not sentence:
            continue
        section = FACT_SECTIONS[key]
        text = prefixed(page.scheme, section, sentence)
        intent = FACT_INTENTS.get(key)
        chunks.append(
            make_chunk(
                page=page,
                chunk_id=f"{page.slug}#{seq:04d}",
                section=section,
                text=text,
                intent_tags=[intent] if intent else [],
            )
        )
        seq += 1
    return chunks, seq


def build_amc_chunks(page: PageSource, start_seq: int) -> tuple[list[Chunk], int]:
    chunks: list[Chunk] = []
    seq = start_seq

    key_info = page.facts.get("key_information") or {}
    info_bits: list[str] = []
    labels = {
        "fund_house": "Fund house",
        "asset_management_company": "Asset management company",
        "amc_incorporation_date": "Incorporated on",
        "sponsor_name": "Sponsor",
        "trustee_organisation": "Trustee organisation",
        "md": "Managing director",
        "ceo": "Chief executive officer",
        "registrar": "Registrar",
        "website": "Website",
    }
    for key, label in labels.items():
        value = key_info.get(key)
        if isinstance(value, list):
            value = ", ".join(str(item) for item in value if item)
        if value:
            info_bits.append(f"{label}: {value}")

    if info_bits:
        text = prefixed(page.scheme, "AMC Profile", ". ".join(info_bits) + ".")
        chunks.append(
            make_chunk(
                page=page,
                chunk_id=f"{page.slug}#{seq:04d}",
                section="AMC Profile",
                text=text,
                intent_tags=["amc_overview"],
            )
        )
        seq += 1

    fund_count = page.facts.get("fund_count")
    if fund_count:
        text = prefixed(
            page.scheme,
            "Fund Range",
            f"HDFC Mutual Fund offers {fund_count} mutual fund schemes listed on this page.",
        )
        chunks.append(
            make_chunk(
                page=page,
                chunk_id=f"{page.slug}#{seq:04d}",
                section="Fund Range",
                text=text,
                intent_tags=["amc_overview"],
            )
        )
        seq += 1

    for block in page.facts.get("about") or []:
        content = (block.get("content") or "").strip()
        if len(content) < MIN_CHUNK_CHARS or is_table_soup(content):
            continue
        title = block.get("title") or "About"
        pieces, seq = chunk_section(
            Section(title=title, blocks=[content]), scheme=page.scheme, seq_start=seq
        )
        for text, section_title, chunk_seq in pieces:
            chunks.append(
                make_chunk(
                    page=page,
                    chunk_id=f"{page.slug}#{chunk_seq:04d}",
                    section=section_title,
                    text=text,
                    intent_tags=["amc_overview"],
                )
            )

    return chunks, seq


# --------------------------------------------------------------------------- #
# Tables (rows are atomic)
# --------------------------------------------------------------------------- #


def looks_like_label(cell: str) -> bool:
    """A header cell must be a word-ish label, never a value like `₹100`."""
    stripped = cell.strip()
    return len(stripped) >= 3 and stripped[0].isalpha()


DIRECTORY_HEADERS = {"fund name", "mutual fund name", "scheme name"}


def is_directory_table(header: list[str]) -> bool:
    """A fund-directory table lists many schemes; its rows would be mis-attributed
    to the page's own scheme, so it must never be indexed."""
    return any(cell.strip().lower() in DIRECTORY_HEADERS for cell in header)


def build_table_chunks(page: PageSource, start_seq: int) -> tuple[list[Chunk], int]:
    """One chunk per table row (atomic); rows are never merged or split.

    Only rows that map to a supported intent are indexed. Holdings tables and the
    fund directory carry no supported intent and are dropped, as is any table
    with performance columns or misaligned columns (a sign the extraction is a
    merged-cell fragment, which would produce wrong label→value pairs).
    """
    chunks: list[Chunk] = []
    seq = start_seq
    used_rows = 0

    for table in page.tables:
        if not table or len(table) < 2:
            continue
        header = [cell.strip() for cell in table[0]]
        width = len(header)
        if width < 2 or not all(looks_like_label(cell) for cell in header):
            continue
        if is_directory_table(header) or is_performance_text(" ".join(header)):
            continue
        data_rows = [[cell.strip() for cell in row] for row in table[1:]]
        if not data_rows or any(len(row) != width for row in data_rows):
            continue

        section = "Table Data"
        for row in data_rows:
            if used_rows >= MAX_TABLE_ROWS_PER_PAGE:
                return chunks, seq
            body = "; ".join(
                f"{header[index]}: {cell}" for index, cell in enumerate(row) if cell
            )
            if len(body) < 20 or is_performance_text(body):
                continue
            intents = tag_intent(body)
            if not intents:
                continue
            text = prefixed(page.scheme, section, body + ".")
            chunks.append(
                make_chunk(
                    page=page,
                    chunk_id=f"{page.slug}#{seq:04d}",
                    section=section,
                    text=text,
                    intent_tags=intents,
                )
            )
            seq += 1
            used_rows += 1
    return chunks, seq


# --------------------------------------------------------------------------- #
# Assembly
# --------------------------------------------------------------------------- #


def make_chunk(
    *, page: PageSource, chunk_id: str, section: str, text: str, intent_tags: list[str]
) -> Chunk:
    require_allowed(page.url)
    return Chunk(
        chunk_id=chunk_id,
        scheme=page.scheme,
        section=section,
        intent_tags=sorted(set(intent_tags)),
        text=text,
        source_url=page.url,
        page_title=page.title,
        fetched_at=page.fetched_at,
        content_hash=content_hash(text),
    )


def build_chunks(pages: list[PageSource]) -> list[Chunk]:
    chunks: list[Chunk] = []
    seen_hashes: set[str] = set()

    for page in pages:
        page_chunks: list[Chunk] = []
        seq = 0

        if page.kind == "amc":
            amc_chunks, seq = build_amc_chunks(page, seq)
            page_chunks.extend(amc_chunks)
        else:
            fact_chunks, seq = build_fact_chunks(page, seq)
            page_chunks.extend(fact_chunks)

        table_chunks, seq = build_table_chunks(page, seq)
        page_chunks.extend(table_chunks)

        # The AMC page's raw text is an 84-fund directory plus `about` prose that
        # facts.json already carries cleanly; indexing it again would duplicate
        # content and attach a fund name as the section of unrelated text.
        prose_sections = [] if page.kind == "amc" else split_by_structure(
            page.text, page.headings
        )
        for section in prose_sections:
            body = " ".join(section.blocks)
            if len(body) < MIN_CHUNK_CHARS or is_performance_text(section.title):
                continue
            pieces, seq = chunk_section(
                section,
                scheme=page.scheme,
                seq_start=seq,
            )
            for text, section_title, chunk_seq in pieces:
                if is_performance_text(section_title):
                    continue
                page_chunks.append(
                    make_chunk(
                        page=page,
                        chunk_id=f"{page.slug}#{chunk_seq:04d}",
                        section=section_title,
                        text=text,
                        intent_tags=tag_intent(text),
                    )
                )

        for chunk in page_chunks:
            if chunk.content_hash in seen_hashes:
                continue
            if len(chunk.text) > MAX_CHUNK_CHARS:
                continue
            seen_hashes.add(chunk.content_hash)
            chunks.append(chunk)

    return chunks


def write_chunks(chunks: list[Chunk], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(json.dumps(chunk.model_dump(mode="json"), ensure_ascii=False) + "\n")
    tmp.replace(path)


def read_chunks(path: Path) -> list[Chunk]:
    return [
        Chunk.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #


def stats(chunks: list[Chunk]) -> str:
    lengths = [len(chunk.text) for chunk in chunks]
    per_scheme: dict[str, int] = {}
    per_intent: dict[str, int] = {}
    for chunk in chunks:
        per_scheme[chunk.scheme] = per_scheme.get(chunk.scheme, 0) + 1
        for intent in chunk.intent_tags:
            per_intent[intent] = per_intent.get(intent, 0) + 1

    lines = [f"chunks: {len(chunks)}"]
    if lengths:
        lines.append(
            f"length  min={min(lengths)}  avg={sum(lengths) // len(lengths)}  max={max(lengths)}"
        )
    lines.append("")
    lines.append("per scheme:")
    for scheme, count in sorted(per_scheme.items()):
        lines.append(f"  {count:4d}  {scheme}")
    lines.append("")
    lines.append("per intent:")
    for intent in INTENT_ORDER:
        marker = "" if per_intent.get(intent) else "   <-- MISSING"
        lines.append(f"  {per_intent.get(intent, 0):4d}  {intent}{marker}")
    return "\n".join(lines)


def missing_intents(chunks: list[Chunk]) -> list[str]:
    covered = {intent for chunk in chunks for intent in chunk.intent_tags}
    return [intent for intent in INTENT_ORDER if intent not in covered]


def validate_chunks(chunks: list[Chunk]) -> list[str]:
    """Refuse to persist a chunk set that breaks a downstream contract."""
    allowed = allowed_urls()
    valid_intents = set(INTENT_TAGS)
    problems: list[str] = []
    seen_ids: set[str] = set()

    if not chunks:
        return ["no chunks produced"]

    for chunk in chunks:
        if chunk.chunk_id in seen_ids:
            problems.append(f"{chunk.chunk_id}: duplicate chunk_id")
        seen_ids.add(chunk.chunk_id)

        if chunk.source_url not in allowed:
            problems.append(f"{chunk.chunk_id}: source_url not in corpus allowlist")
        if not chunk.text.strip():
            problems.append(f"{chunk.chunk_id}: empty text")
        if len(chunk.text) > MAX_CHUNK_CHARS:
            problems.append(f"{chunk.chunk_id}: {len(chunk.text)} chars > {MAX_CHUNK_CHARS}")
        if not set(chunk.intent_tags) <= valid_intents:
            problems.append(f"{chunk.chunk_id}: unknown intent tag")
        if not chunk.text.startswith(f"Scheme: {chunk.scheme}\nSection: "):
            problems.append(f"{chunk.chunk_id}: missing self-describing header")

    return problems


def inspect_chunk(chunk_id: str) -> int:
    from config.settings import get_settings

    settings = get_settings()
    manifest_path = settings.data_dir / "manifest.json"
    if not manifest_path.exists():
        print(f"no manifest at {manifest_path}; run the load stage first", file=sys.stderr)
        return 1

    chunks = build_chunks(load_pages(settings.data_dir / "raw", manifest_path))
    match = next((chunk for chunk in chunks if chunk.chunk_id == chunk_id), None)
    if match is None:
        print(f"chunk not found: {chunk_id}", file=sys.stderr)
        return 1
    print(match.model_dump_json(indent=2))
    return 0


def run(dry_run: bool = False) -> int:
    from config.settings import get_settings

    settings = get_settings()
    raw_dir = settings.data_dir / "raw"
    manifest_path = settings.data_dir / "manifest.json"
    chunks_path = settings.data_dir / "chunks" / "chunks.jsonl"

    if not manifest_path.exists():
        print(
            f"no manifest at {manifest_path}; run `./groww ingest --stage load` first",
            file=sys.stderr,
        )
        return 1

    chunks = build_chunks(load_pages(raw_dir, manifest_path))
    problems = validate_chunks(chunks)
    if problems:
        print("chunk validation failed:", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        return 1

    if not dry_run:
        write_chunks(chunks, chunks_path)

    print(stats(chunks))
    if not dry_run:
        print(f"\nwritten: {chunks_path}")
    else:
        print("\ndry run — nothing written")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.stages.chunker", description=__doc__)
    parser.add_argument("--inspect", metavar="CHUNK_ID", help="print one chunk as JSON")
    parser.add_argument("--stats", action="store_true", help="print chunk statistics")
    parser.add_argument("--dry-run", action="store_true", help="build but do not write")
    args = parser.parse_args(argv)

    if args.inspect:
        return inspect_chunk(args.inspect)

    return run(dry_run=args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
