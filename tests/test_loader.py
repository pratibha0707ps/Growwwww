"""Stage 1 (Loading) gates. All tests are offline via httpx.MockTransport."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import httpx
import pytest

from config.corpus import PageEntry, allowed_urls, load_corpus
from src.stages import loader

REPO_ROOT = Path(__file__).resolve().parents[1]
CORPUS = load_corpus()
KIND_BY_URL = {page.url: page.kind for page in CORPUS.pages}


def scheme_props(lock_in: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "mfServerSideData": {
            "scheme_name": "HDFC Flexi Cap Fund Direct Growth",
            "fund_house": "HDFC Mutual Fund",
            "category": "Equity",
            "sub_category": "Flexi Cap",
            "plan_type": "Direct",
            "expense_ratio": 0.74,
            "base_expense_ratio": 0.56,
            "exit_load": "Exit load of 1% if redeemed within 1 year",
            "min_sip_investment": 100,
            "min_investment_amount": 100,
            "benchmark_name": "NIFTY 500 Total Return Index",
            "aum": 110441.27,
            "nav": 2456.504,
            "nav_date": "2026-11-30",
            "launch_date": "2013-01-01",
            "fund_manager": "Test Manager",
            "registrar_agent": "CAMS",
            "lock_in": lock_in or {"years": None, "months": None, "days": None},
            # performance fields must never reach facts.json
            "return_stats": [{"risk": "Very High", "return1y": 7.82, "return3y": 62.25}],
            "simple_return": {"risk_rating": None, "return1y": 7.82},
            "stats": [{"type": "FUND_RETURN", "stat_1y": 7.78}],
        }
    }


def amc_props() -> dict[str, Any]:
    return {
        "amcMainPageData": [
            {
                "amcs": [{"name": "Canara Robeco Mutual Fund"}],
                "content_list": [],
                "fund_categories": [],
            },
            {
                "search_id": "hdfc-mutual-funds",
                "contentList": [
                    {"title": "HDFC Mutual Fund", "content": "<p>HDFC AMC overview text.</p>"}
                ],
                "key_information": {
                    "fund_house": "HDFC Mutual Fund",
                    "ceo": "Navneet Munot",
                    "amc_incorporation_date": "1999-12-10T00:00",
                },
            },
            {
                "total_results": 84,
                "content": [
                    {
                        "fund_name": "HDFC Flexi Cap Fund",
                        "category": "Equity",
                        "sub_category": "Flexi Cap",
                        "expense_ratio": "0.74",
                        "exit_load": "Nil",
                        "min_sip_investment": 100,
                        "aum": 110441.27,
                        "return1y": 7.82,
                    }
                ],
            },
        ]
    }


def props_for(url: str) -> dict[str, Any]:
    if KIND_BY_URL[url] == "amc":
        return amc_props()
    if "elss" in url:
        return scheme_props(lock_in={"years": 3, "months": 0, "days": 0})
    return scheme_props()


def fake_html(page_props: dict[str, Any] | None = None, title: str = "HDFC Fund Page") -> str:
    filler = (
        "This section describes the scheme details for readers in plain language. "
        "It is written to be long enough for main-content extraction. "
    ) * 60
    props = page_props if page_props is not None else scheme_props()
    payload = json.dumps({"props": {"pageProps": props}})
    return f"""<html><head><title>{title}</title></head>
<body>
  <h1>{title}</h1>
  <h2>Expense Ratio</h2>
  <p>Expense ratio information for the scheme.</p>
  <table>
    <tr><th>Expense ratio</th><td>0.74%</td></tr>
    <tr><th>Exit load</th><td>1% if redeemed within 1 year</td></tr>
    <tr><th>Min. SIP</th><td>100</td></tr>
  </table>
  <h2>Exit Load</h2><p>Exit load applies as above.</p>
  <h2>Riskometer</h2><p>Very high risk.</p>
  <h2>Benchmark</h2><p>NIFTY 500 TRI</p>
  <p>{filler}</p>
  <script id="__NEXT_DATA__" type="application/json">{payload}</script>
</body></html>"""


def make_client(
    *,
    html_for: dict[str, str] | None = None,
    status_for: dict[str, int] | None = None,
    recorder: list[str] | None = None,
) -> httpx.Client:
    html_for = html_for or {}
    status_for = status_for or {}

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if recorder is not None:
            recorder.append(url)
        status = status_for.get(url, 200)
        if status != 200:
            return httpx.Response(status, text="error", request=request)
        body = html_for.get(url) or fake_html(props_for(url), title=KIND_BY_URL[url])
        return httpx.Response(200, text=body, request=request)

    return httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=True)


def url_of(kind: str, contains: str = "") -> str:
    for page in CORPUS.pages:
        if page.kind == kind and contains in page.url:
            return page.url
    raise AssertionError(f"no {kind} page matching {contains!r}")


# --------------------------------------------------------------------------- #
# Happy path
# --------------------------------------------------------------------------- #


def test_loads_all_pages_and_writes_artifacts(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    manifest_path = tmp_path / "manifest.json"

    report = loader.load_corpus_pages(
        client=make_client(), raw_dir=raw_dir, manifest_path=manifest_path
    )

    assert report.ok, report.errors
    assert len(report.pages) == 5
    assert report.written is True

    for page in report.pages:
        slug = page.entry.slug
        for suffix in ("html", "txt", "tables.json", "headings.json", "data.json", "facts.json"):
            assert (raw_dir / f"{slug}.{suffix}").exists(), f"{slug}.{suffix} missing"

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["amc"] == "HDFC Mutual Fund"
    assert len(manifest["pages"]) == 5

    entry = manifest["pages"][0]
    for key in (
        "slug",
        "url",
        "final_url",
        "kind",
        "title",
        "scheme",
        "fetched_at",
        "http_status",
        "sha256",
        "char_count",
        "intents_covered",
    ):
        assert key in entry
    assert entry["http_status"] == 200
    assert len(entry["sha256"]) == 64
    assert entry["fetched_at"].endswith("Z")


def test_every_url_fetched_comes_from_allowlist_and_only_once(tmp_path: Path) -> None:
    recorded: list[str] = []
    loader.load_corpus_pages(
        client=make_client(recorder=recorded),
        raw_dir=tmp_path / "raw",
        manifest_path=tmp_path / "manifest.json",
    )

    assert len(recorded) == 5
    assert set(recorded) == allowed_urls()


def test_dry_run_writes_nothing(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"

    report = loader.load_corpus_pages(
        client=make_client(),
        raw_dir=raw_dir,
        manifest_path=tmp_path / "manifest.json",
        dry_run=True,
    )

    assert report.ok
    assert report.written is False
    assert not raw_dir.exists()
    assert not (tmp_path / "manifest.json").exists()


# --------------------------------------------------------------------------- #
# Failure modes
# --------------------------------------------------------------------------- #


def test_non_allowlisted_entry_is_rejected() -> None:
    rogue = PageEntry(
        slug="rogue",
        kind="scheme",
        title="Rogue",
        scheme="Rogue",
        url="https://example.com/blog/hdfc-fund",
    )
    with pytest.raises(ValueError):
        loader.load_page(rogue, make_client())


def test_http_error_is_reported_and_blocks_manifest(tmp_path: Path) -> None:
    url = url_of("scheme")
    manifest_path = tmp_path / "manifest.json"

    report = loader.load_corpus_pages(
        client=make_client(status_for={url: 404}),
        raw_dir=tmp_path / "raw",
        manifest_path=manifest_path,
    )

    assert not report.ok
    assert len(report.errors) == 1
    assert "http_status=404" in next(iter(report.errors.values()))
    assert report.written is False
    assert not manifest_path.exists()


def test_too_short_page_is_rejected(tmp_path: Path) -> None:
    url = url_of("scheme")
    report = loader.load_corpus_pages(
        client=make_client(html_for={url: "<html><body><p>hi</p></body></html>"}),
        raw_dir=tmp_path / "raw",
        manifest_path=tmp_path / "manifest.json",
    )

    assert not report.ok
    error = next(iter(report.errors.values()))
    assert "char_count" in error
    assert "no embedded page data" in error


def test_missing_embedded_data_is_rejected(tmp_path: Path) -> None:
    url = url_of("scheme")
    bland = "<html><body><p>" + ("Lorem ipsum dolor sit amet. " * 200) + "</p></body></html>"

    report = loader.load_corpus_pages(
        client=make_client(html_for={url: bland}),
        raw_dir=tmp_path / "raw",
        manifest_path=tmp_path / "manifest.json",
    )

    assert not report.ok
    assert "no embedded page data" in next(iter(report.errors.values()))


def test_missing_required_fact_is_rejected(tmp_path: Path) -> None:
    url = url_of("scheme")
    broken = scheme_props()
    del broken["mfServerSideData"]["expense_ratio"]

    report = loader.load_corpus_pages(
        client=make_client(html_for={url: fake_html(broken)}),
        raw_dir=tmp_path / "raw",
        manifest_path=tmp_path / "manifest.json",
    )

    assert not report.ok
    assert "expense_ratio" in next(iter(report.errors.values()))


def test_unknown_slug_raises() -> None:
    with pytest.raises(loader.LoadError):
        loader.load_corpus_pages(client=make_client(), slugs=["does-not-exist"], dry_run=True)


# --------------------------------------------------------------------------- #
# Facts extraction
# --------------------------------------------------------------------------- #


def test_scheme_facts_are_extracted() -> None:
    entry = next(page for page in CORPUS.pages if page.kind == "scheme")
    page = loader.build_page(entry, fake_html(props_for(entry.url)), 200, entry.url)

    facts = page.facts
    assert facts["scheme_name"] == "HDFC Flexi Cap Fund Direct Growth"
    assert facts["expense_ratio"] == 0.74
    assert facts["min_sip_investment"] == 100
    assert facts["benchmark"] == "NIFTY 500 Total Return Index"
    assert facts["riskometer"] == "Very High"
    assert facts["exit_load"].startswith("Exit load of 1%")
    assert facts["page_kind"] == "scheme"

    assert "expense_ratio" in facts["intents_covered"]
    assert "minimum_sip" in facts["intents_covered"]
    assert "riskometer" in facts["intents_covered"]
    assert "benchmark" in facts["intents_covered"]


def test_performance_fields_never_reach_facts() -> None:
    entry = next(page for page in CORPUS.pages if page.kind == "scheme")
    page = loader.build_page(entry, fake_html(props_for(entry.url)), 200, entry.url)
    serialized = json.dumps(page.facts)

    assert "return1y" not in serialized
    assert "return3y" not in serialized
    assert "stat_1y" not in serialized


def test_elss_lock_in_is_formatted() -> None:
    entry = next(page for page in CORPUS.pages if "elss" in page.url)
    page = loader.build_page(entry, fake_html(props_for(entry.url)), 200, entry.url)

    assert page.facts["lock_in"] == "3 years"
    assert "elss_lock_in" in page.facts["intents_covered"]


def test_amc_facts_are_extracted() -> None:
    entry = next(page for page in CORPUS.pages if page.kind == "amc")
    page = loader.build_page(entry, fake_html(props_for(entry.url)), 200, entry.url)

    facts = page.facts
    assert facts["page_kind"] == "amc"
    assert facts["amc_name"] == "HDFC Mutual Fund"
    assert facts["fund_count"] == 84
    assert facts["key_information"]["ceo"] == "Navneet Munot"
    assert facts["funds"][0]["name"] == "HDFC Flexi Cap Fund"
    assert "return1y" not in json.dumps(facts)
    assert facts["intents_covered"] == ["amc_overview"]


def test_headings_and_tables_are_extracted() -> None:
    extracted = loader.extract_content(fake_html())

    texts = [h.text for h in extracted.headings]
    assert "Expense Ratio" in texts
    assert "Riskometer" in texts
    assert all(1 <= h.level <= 6 for h in extracted.headings)

    flat = " | ".join(cell for table in extracted.tables for row in table.rows for cell in row)
    assert "Expense ratio" in flat
    assert "0.74%" in flat


# --------------------------------------------------------------------------- #
# Structural rule: this module is not a crawler
# --------------------------------------------------------------------------- #


def _executable_source(path: Path) -> str:
    """Source with docstrings stripped, so docs may discuss crawling."""
    import ast

    tree = ast.parse(path.read_text(encoding="utf-8"))
    doc_owner = (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    for node in ast.walk(tree):
        if isinstance(node, doc_owner) and node.body:
            head = node.body[0]
            if isinstance(head, ast.Expr) and isinstance(head.value, ast.Constant):
                if isinstance(head.value.value, str):
                    node.body = node.body[1:]
    return ast.unparse(tree)


def test_loader_never_resolves_links() -> None:
    code = _executable_source(REPO_ROOT / "src" / "stages" / "loader.py")
    for banned in ("follow_links", "crawl", "href", "iterlinks", "Queue"):
        assert banned not in code, f"loader code must not contain {banned!r}"


def test_loader_has_no_source_url_literals() -> None:
    source = (REPO_ROOT / "src" / "stages" / "loader.py").read_text(encoding="utf-8")
    assert not re.search(r"groww\.in/mutual-funds", source)
