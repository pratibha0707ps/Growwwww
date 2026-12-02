"""STAGE 1 — Loading.

Fetches ONLY the pages in `config/corpus.yaml` and persists an immutable snapshot
per page plus an ingest manifest.

Groww serves these pages as Next.js: the scheme facts (expense ratio, exit load,
minimum SIP, lock-in, riskometer, benchmark) live in the page's own
`__NEXT_DATA__` payload, not in server-rendered prose. Loading therefore keeps:

  <slug>.html          verbatim response
  <slug>.txt           extracted main text (trafilatura)
  <slug>.tables.json   HTML tables
  <slug>.headings.json document headings
  <slug>.data.json     the page's own server-side payload (provenance)
  <slug>.facts.json    curated, allowlisted facts (performance excluded)

Hard rules (architecture §4):
  * The public API accepts a `PageEntry`, never a raw URL.
  * No link following: no link discovery, no URL queue, no anchor resolution.
  * All five pages must load and pass sanity checks, or the build fails.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import trafilatura
from bs4 import BeautifulSoup

from config.corpus import Corpus, PageEntry, load_corpus, require_allowed

USER_AGENT = "groww-mf-faq/0.1 (demo corpus loader; facts-only)"
REQUEST_TIMEOUT = 30.0
MAX_ATTEMPTS = 3
BACKOFF_SECONDS = (1.0, 2.0, 4.0)

MIN_CHARS = 1500
MIN_FACT_LABELS = 2
MIN_SCHEME_INTENTS = 4

# label found in page text -> canonical intent tag
FACT_LABELS: dict[str, str] = {
    "expense ratio": "expense_ratio",
    "exit load": "exit_load",
    "minimum sip": "minimum_sip",
    "min. sip": "minimum_sip",
    "minimum investment": "minimum_investment",
    "lock-in": "elss_lock_in",
    "lock in": "elss_lock_in",
    "riskometer": "riskometer",
    "benchmark": "benchmark",
}

# Keys copied into facts.json for scheme pages. Performance fields (returns,
# CAGR, stats, peer comparison) are deliberately excluded: PRD forbids
# computing or comparing returns.
SCHEME_FACT_KEYS = (
    "scheme_name",
    "fund_name",
    "fund_house",
    "amc",
    "category",
    "sub_category",
    "plan_type",
    "expense_ratio",
    "base_expense_ratio",
    "exit_load",
    "min_sip_investment",
    "min_investment_amount",
    "benchmark_name",
    "aum",
    "nav",
    "nav_date",
    "launch_date",
    "fund_manager",
    "registrar_agent",
    "risk",
)

AMC_KEY_INFORMATION_KEYS = (
    "fund_house",
    "asset_management_company",
    "amc_incorporation_date",
    "sponsor_name",
    "trustee_organisation",
    "md",
    "ceo",
    "registrar",
    "website",
)

_HEADING_RE = re.compile(r"^h[1-6]$")
_WS_RE = re.compile(r"[ \t\u00a0]+")
_MULTI_NL_RE = re.compile(r"\n{3,}")
_TAG_RE = re.compile(r"<[^>]+>")


class LoadError(RuntimeError):
    """A page could not be loaded or failed sanity checks."""


@dataclass(slots=True)
class Heading:
    level: int
    text: str


@dataclass(slots=True)
class Table:
    rows: list[list[str]]


@dataclass(slots=True)
class Extracted:
    text: str
    headings: list[Heading]
    tables: list[Table]


@dataclass(slots=True)
class RawPage:
    entry: PageEntry
    final_url: str
    http_status: int
    fetched_at: datetime
    html: str
    text: str
    headings: list[Heading]
    tables: list[Table]
    page_props: dict[str, Any]
    facts: dict[str, Any]

    @property
    def char_count(self) -> int:
        return len(self.text)

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.html.encode("utf-8")).hexdigest()

    @property
    def labels_found(self) -> list[str]:
        haystack = self.searchable_text.lower()
        return sorted({intent for label, intent in FACT_LABELS.items() if label in haystack})

    @property
    def searchable_text(self) -> str:
        table_text = "\n".join(cell for table in self.tables for row in table.rows for cell in row)
        return f"{self.text}\n{table_text}"

    @property
    def intents_covered(self) -> list[str]:
        return list(self.facts.get("intents_covered", []))

    def to_manifest_entry(self) -> dict[str, object]:
        return {
            "slug": self.entry.slug,
            "url": self.entry.url,
            "final_url": self.final_url,
            "kind": self.entry.kind,
            "title": self.entry.title,
            "scheme": self.entry.scheme,
            "fetched_at": iso_z(self.fetched_at),
            "http_status": self.http_status,
            "sha256": self.sha256,
            "char_count": self.char_count,
            "table_count": len(self.tables),
            "heading_count": len(self.headings),
            "labels_found": self.labels_found,
            "intents_covered": self.intents_covered,
        }


@dataclass(slots=True)
class LoadReport:
    pages: list[RawPage] = field(default_factory=list)
    errors: dict[str, str] = field(default_factory=dict)
    written: bool = False

    @property
    def ok(self) -> bool:
        return not self.errors


def iso_z(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def normalize(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    text = _WS_RE.sub(" ", text)
    lines = [line.strip() for line in text.split("\n")]
    return _MULTI_NL_RE.sub("\n\n", "\n".join(lines)).strip()


def strip_html(value: str) -> str:
    return normalize(_TAG_RE.sub(" ", value or ""))


def extract_embedded_page_props(html: str) -> dict[str, Any] | None:
    """Return the page's own `__NEXT_DATA__.props.pageProps`, if present."""
    soup = BeautifulSoup(html, "lxml")
    node = soup.find("script", id="__NEXT_DATA__")
    if node is None or not node.string:
        return None
    try:
        payload = json.loads(node.string)
    except json.JSONDecodeError:
        return None
    return (payload.get("props") or {}).get("pageProps") or None


def format_lock_in(lock_in: Any) -> str | None:
    if not isinstance(lock_in, dict):
        return None
    parts = [
        f"{int(lock_in[key])} {unit}"
        for key, unit in (("years", "years"), ("months", "months"), ("days", "days"))
        if lock_in.get(key)
    ]
    if not parts:
        return None
    return parts[0] if len(parts) == 1 else " ".join(parts)


def scheme_intents(facts: dict[str, Any]) -> list[str]:
    intents: list[str] = []
    if facts.get("expense_ratio") is not None:
        intents.append("expense_ratio")
    if facts.get("exit_load"):
        intents.append("exit_load")
    if facts.get("min_sip_investment") is not None:
        intents.append("minimum_sip")
    if facts.get("lock_in"):
        intents.append("elss_lock_in")
    if facts.get("riskometer"):
        intents.append("riskometer")
    if facts.get("benchmark"):
        intents.append("benchmark")
    return intents


def extract_riskometer(mf: dict[str, Any]) -> str | None:
    """Riskometer lives in different spots across Groww templates."""
    if mf.get("risk"):
        return mf["risk"]
    for collection in ("return_stats", "simple_return"):
        value = mf.get(collection)
        if isinstance(value, dict) and value.get("risk"):
            return value["risk"]
        if isinstance(value, list):
            for item in value:
                if isinstance(item, dict) and item.get("risk"):
                    return item["risk"]
    return None


def build_scheme_facts(page_props: dict[str, Any]) -> dict[str, Any]:
    mf = page_props.get("mfServerSideData") or {}
    facts = {key: mf.get(key) for key in SCHEME_FACT_KEYS if key in mf}

    facts["riskometer"] = extract_riskometer(mf)
    facts["benchmark"] = mf.get("benchmark_name")
    facts["lock_in"] = format_lock_in(mf.get("lock_in"))

    for key in ("exit_load", "scheme_name", "fund_house", "benchmark"):
        if isinstance(facts.get(key), str):
            facts[key] = normalize(facts[key])

    facts["intents_covered"] = scheme_intents(facts)
    facts["page_kind"] = "scheme"
    return facts


def build_amc_facts(page_props: dict[str, Any]) -> dict[str, Any]:
    blocks = page_props.get("amcMainPageData") or []
    if not isinstance(blocks, list):
        blocks = [blocks]

    amc_block = next((b for b in blocks if isinstance(b, dict) and b.get("key_information")), {})
    funds_block = next(
        (b for b in blocks if isinstance(b, dict) and isinstance(b.get("content"), list)), {}
    )

    key_information = amc_block.get("key_information") or {}
    about = [
        {"title": normalize(item.get("title", "")), "content": strip_html(item.get("content", ""))}
        for item in amc_block.get("contentList") or []
        if item.get("content")
    ]

    funds = [
        {
            "name": normalize(fund.get("fund_name") or ""),
            "category": fund.get("category"),
            "sub_category": fund.get("sub_category"),
            "expense_ratio": fund.get("expense_ratio"),
            "exit_load": normalize(fund.get("exit_load") or ""),
            "min_sip_investment": fund.get("min_sip_investment"),
            "aum": fund.get("aum"),
        }
        for fund in funds_block.get("content") or []
        if fund.get("fund_name")
    ]

    facts: dict[str, Any] = {
        "page_kind": "amc",
        "amc_name": key_information.get("fund_house")
        or (about[0]["title"] if about else None),
        "key_information": {
            key: key_information.get(key)
            for key in AMC_KEY_INFORMATION_KEYS
            if key_information.get(key)
        },
        "about": about,
        "fund_count": funds_block.get("total_results") or len(funds),
        "funds": funds,
    }
    facts["intents_covered"] = ["amc_overview"]
    return facts


def build_facts(page_props: dict[str, Any], kind: str) -> dict[str, Any]:
    return build_amc_facts(page_props) if kind == "amc" else build_scheme_facts(page_props)


def extract_content(html: str) -> Extracted:
    """Main content via trafilatura; headings and tables via BeautifulSoup.

    Deliberately does not resolve or collect anchors: this is not a crawler.
    """
    body = trafilatura.extract(
        html,
        include_comments=False,
        include_tables=True,
        favor_recall=True,
        output_format="txt",
    )
    text = normalize(body or "")

    soup = BeautifulSoup(html, "lxml")

    headings = [
        Heading(level=int(node.name[1]), text=normalize(node.get_text(" ", strip=True)))
        for node in soup.find_all(_HEADING_RE)
        if normalize(node.get_text(" ", strip=True))
    ]

    tables: list[Table] = []
    for table in soup.find_all("table"):
        rows: list[list[str]] = []
        for row in table.find_all("tr"):
            cells = [
                normalize(cell.get_text(" ", strip=True))
                for cell in row.find_all(["th", "td"])
            ]
            if any(cells):
                rows.append(cells)
        if rows:
            tables.append(Table(rows=rows))

    return Extracted(text=text, headings=headings, tables=tables)


def fetch_page(entry: PageEntry, client: httpx.Client | None = None) -> tuple[str, int, str]:
    """Fetch one allowlisted page. Returns (html, status, final_url)."""
    require_allowed(entry.url)

    owns_client = client is None
    if client is None:
        client = httpx.Client(
            follow_redirects=True,
            timeout=REQUEST_TIMEOUT,
            headers={"User-Agent": USER_AGENT, "Accept": "text/html"},
        )

    try:
        last_error: Exception | None = None
        for attempt in range(MAX_ATTEMPTS):
            try:
                response = client.get(entry.url)
            except httpx.HTTPError as exc:  # network-level failure
                last_error = exc
                if attempt < MAX_ATTEMPTS - 1:
                    time.sleep(BACKOFF_SECONDS[min(attempt, len(BACKOFF_SECONDS) - 1)])
                    continue
                raise LoadError(
                    f"{entry.slug}: network error after {MAX_ATTEMPTS} attempts: {exc}"
                ) from exc

            if response.status_code >= 500 and attempt < MAX_ATTEMPTS - 1:
                time.sleep(BACKOFF_SECONDS[min(attempt, len(BACKOFF_SECONDS) - 1)])
                continue

            return response.text, response.status_code, str(response.url)

        raise LoadError(f"{entry.slug}: exhausted retries: {last_error}")
    finally:
        if owns_client:
            client.close()


def build_page(entry: PageEntry, html: str, status: int, final_url: str) -> RawPage:
    extracted = extract_content(html)
    page_props = extract_embedded_page_props(html) or {}
    facts = build_facts(page_props, entry.kind) if page_props else {}
    return RawPage(
        entry=entry,
        final_url=final_url,
        http_status=status,
        fetched_at=datetime.now(timezone.utc),
        html=html,
        text=extracted.text,
        headings=extracted.headings,
        tables=extracted.tables,
        page_props=page_props,
        facts=facts,
    )


def validate_page(page: RawPage) -> list[str]:
    problems: list[str] = []
    if page.http_status != 200:
        problems.append(f"http_status={page.http_status}")
    if page.char_count < MIN_CHARS:
        problems.append(f"char_count={page.char_count} < {MIN_CHARS}")
    if not page.tables:
        problems.append("no tables extracted")
    if not page.page_props:
        problems.append("no embedded page data")
        return problems

    if page.entry.kind == "amc":
        if not page.facts.get("amc_name"):
            problems.append("amc_name missing")
        if not page.facts.get("funds"):
            problems.append("amc fund list missing")
        return problems

    required = ("scheme_name", "expense_ratio", "exit_load", "min_sip_investment", "benchmark")
    missing = [key for key in required if page.facts.get(key) in (None, "")]
    if missing:
        problems.append(f"facts missing: {','.join(missing)}")
    if not page.facts.get("riskometer"):
        problems.append("riskometer missing")

    covered = page.facts.get("intents_covered", [])
    if len(covered) < MIN_SCHEME_INTENTS:
        problems.append(f"intents_covered={covered} < {MIN_SCHEME_INTENTS}")
    return problems


def load_page(entry: PageEntry, client: httpx.Client | None = None) -> RawPage:
    html, status, final_url = fetch_page(entry, client)
    page = build_page(entry, html, status, final_url)

    problems = validate_page(page)
    if problems:
        raise LoadError(f"{entry.slug}: " + "; ".join(problems))
    return page


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def write_artifacts(page: RawPage, raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    slug = page.entry.slug
    (raw_dir / f"{slug}.html").write_text(page.html, encoding="utf-8")
    (raw_dir / f"{slug}.txt").write_text(page.text, encoding="utf-8")
    _write_json(
        raw_dir / f"{slug}.tables.json",
        [{"rows": table.rows} for table in page.tables],
    )
    _write_json(
        raw_dir / f"{slug}.headings.json",
        [{"level": h.level, "text": h.text} for h in page.headings],
    )
    _write_json(raw_dir / f"{slug}.data.json", page.page_props)
    _write_json(raw_dir / f"{slug}.facts.json", page.facts)


def build_manifest(pages: Iterable[RawPage], corpus: Corpus) -> dict[str, object]:
    ordered = sorted(pages, key=lambda page: page.entry.slug)
    return {
        "generated_at": iso_z(datetime.now(timezone.utc)),
        "amc": corpus.amc,
        "allowed_host": corpus.allowed_host,
        "pages": [page.to_manifest_entry() for page in ordered],
    }


def load_corpus_pages(
    *,
    client: httpx.Client | None = None,
    raw_dir: Path | None = None,
    manifest_path: Path | None = None,
    dry_run: bool = False,
    slugs: Iterable[str] | None = None,
) -> LoadReport:
    """Load every corpus page. Collects all failures; writes nothing on error."""
    from config.settings import get_settings

    settings = get_settings()
    corpus = load_corpus()
    raw_dir = raw_dir or settings.data_dir / "raw"
    manifest_path = manifest_path or settings.data_dir / "manifest.json"

    wanted = set(slugs) if slugs else None
    selected = [page for page in corpus.pages if wanted is None or page.slug in wanted]
    if wanted is not None:
        unknown = wanted - {page.slug for page in corpus.pages}
        if unknown:
            raise LoadError(f"unknown slug(s): {', '.join(sorted(unknown))}")

    report = LoadReport()
    for entry in selected:
        try:
            page = load_page(entry, client)
        except LoadError as exc:
            report.errors[entry.slug] = str(exc).removeprefix(f"{entry.slug}: ")
            continue
        report.pages.append(page)
        if not dry_run:
            write_artifacts(page, raw_dir)

    if report.ok and not dry_run:
        _write_json(manifest_path, build_manifest(report.pages, corpus))
        report.written = True

    return report


def format_report(report: LoadReport) -> str:
    header = f"{'slug':34} {'status':>6} {'chars':>8} {'tables':>6}  intents"
    lines = [header, "-" * len(header)]
    for page in sorted(report.pages, key=lambda p: p.entry.slug):
        intents = ",".join(page.intents_covered) or "-"
        lines.append(
            f"{page.entry.slug:34} {page.http_status:>6} {page.char_count:>8} "
            f"{len(page.tables):>6}  {intents}"
        )
    for slug, error in sorted(report.errors.items()):
        lines.append(f"FAILED {slug}: {error}")
    lines.append("")
    lines.append(
        f"{len(report.pages)}/{len(report.pages) + len(report.errors)} pages loaded"
        + (" — artifacts written" if report.written else " — nothing written")
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.stages.loader", description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="fetch and validate only")
    parser.add_argument("--slug", action="append", help="limit to a slug (repeatable)")
    parser.add_argument("--raw-dir", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    args = parser.parse_args(argv)

    try:
        report = load_corpus_pages(
            raw_dir=args.raw_dir,
            manifest_path=args.manifest,
            dry_run=args.dry_run,
            slugs=args.slug,
        )
    except LoadError as exc:
        print(f"load aborted: {exc}", file=sys.stderr)
        return 1

    print(format_report(report))
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
