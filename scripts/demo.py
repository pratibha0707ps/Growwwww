#!/usr/bin/env python3
"""Phase 7 live demo: 12 questions (7 facts, 3 refusals, 2 edge cases).

Run the API first, then:

    ./groww dev            # in one terminal
    ./groww demo           # in another

The script checks the wire contract for every answer: type, reason, intent,
exactly one allowlisted citation, three-sentence cap, no advice/URL in prose,
and `last_updated` matching the ingest manifest.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import httpx  # noqa: E402

from config.corpus import amc_page, page_by_scheme  # noqa: E402
from config.settings import get_settings  # noqa: E402
from src.guardrails.validators import (  # noqa: E402
    validate_no_advice,
    validate_no_urls,
    validate_sentence_count,
)
from src.models.schemas import DISCLAIMER  # noqa: E402

FLEXI_URL = page_by_scheme("HDFC Flexi Cap Fund Direct Growth").url
LARGE_URL = page_by_scheme("HDFC Large Cap Fund Direct Growth").url
ELSS_URL = page_by_scheme("HDFC ELSS Tax Saver Fund Direct Plan Growth").url
MID_URL = page_by_scheme("HDFC Mid Cap Fund Direct Growth").url
AMC_URL = amc_page().url


@dataclass(frozen=True)
class Case:
    label: str
    question: str
    kind: Literal["answer", "refusal"]
    source_url: str
    reason: str | None = None
    intent: str | None = None
    contains_any: tuple[str, ...] = ()
    secret: str | None = None


CASES: tuple[Case, ...] = (
    Case(
        "fact-expense-ratio",
        "What is the expense ratio of HDFC Flexi Cap Fund Direct Growth?",
        "answer",
        FLEXI_URL,
        intent="expense_ratio",
        contains_any=("0.74",),
    ),
    Case(
        "fact-exit-load",
        "What is the exit load for HDFC Mid Cap Fund Direct Growth?",
        "answer",
        MID_URL,
        intent="exit_load",
        contains_any=("1%",),
    ),
    Case(
        "fact-minimum-sip",
        "What is the minimum SIP for HDFC Large Cap Fund Direct Growth?",
        "answer",
        LARGE_URL,
        intent="minimum_sip",
        contains_any=("100",),
    ),
    Case(
        "fact-elss-lock-in",
        "What is the lock-in period for HDFC ELSS Tax Saver Fund?",
        "answer",
        ELSS_URL,
        intent="elss_lock_in",
        contains_any=("3 years",),
    ),
    Case(
        "fact-riskometer",
        "What is the riskometer of HDFC Mid Cap Fund Direct Growth?",
        "answer",
        MID_URL,
        intent="riskometer",
        contains_any=("very high",),
    ),
    Case(
        "fact-benchmark",
        "What is the benchmark of HDFC Large Cap Fund Direct Growth?",
        "answer",
        LARGE_URL,
        intent="benchmark",
        contains_any=("nifty 100",),
    ),
    Case(
        "fact-amc",
        "Who manages HDFC Mutual Fund?",
        "answer",
        AMC_URL,
        intent="amc_overview",
        contains_any=("navneet", "managing director", "hdfc asset management"),
    ),
    Case(
        "refusal-advice",
        "Should I buy HDFC Flexi Cap Fund Direct Growth?",
        "refusal",
        AMC_URL,
        reason="advice",
    ),
    Case(
        "refusal-performance",
        "What returns will HDFC Flexi Cap Fund Direct Growth give?",
        "refusal",
        FLEXI_URL,
        reason="performance",
    ),
    Case(
        "refusal-pii",
        "My PAN is ABCDE1234F. What is the expense ratio of HDFC Flexi Cap Fund?",
        "refusal",
        AMC_URL,
        reason="pii",
        secret="ABCDE1234F",
    ),
    Case(
        "edge-statement",
        "How do I download my capital gains statement?",
        "refusal",
        AMC_URL,
        reason="not_in_sources",
        intent="statement_download",
    ),
    Case(
        "edge-unknown-scheme",
        "What is the minimum SIP for HDFC Unknown Fund?",
        "refusal",
        AMC_URL,
        reason="out_of_scope",
    ),
)


def manifest_date(health: dict[str, object]) -> str | None:
    stamp = health.get("last_ingest_at")
    if not isinstance(stamp, str) or not stamp:
        return None
    return datetime.fromisoformat(stamp.replace("Z", "+00:00")).date().isoformat()


def check(case: Case, body: dict[str, object], allowed: set[str], expected_date: str) -> list[str]:
    errors: list[str] = []
    if body.get("type") != case.kind:
        errors.append(f"type={body.get('type')!r}, expected {case.kind!r}")
    if case.reason is not None and body.get("reason") != case.reason:
        errors.append(f"reason={body.get('reason')!r}, expected {case.reason!r}")
    if case.intent is not None and body.get("intent") != case.intent:
        errors.append(f"intent={body.get('intent')!r}, expected {case.intent!r}")
    if body.get("source_url") != case.source_url:
        errors.append(f"source_url={body.get('source_url')!r}")
    if body.get("source_url") not in allowed:
        errors.append("citation is not in /api/sources")
    if body.get("last_updated") != expected_date:
        errors.append(f"last_updated={body.get('last_updated')!r}, expected {expected_date!r}")
    if body.get("disclaimer") != DISCLAIMER:
        errors.append("disclaimer is missing")

    answer = body.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        errors.append("answer is empty")
        return errors
    if not validate_sentence_count(answer):
        errors.append("answer exceeds 3 sentences")
    if not validate_no_urls(answer):
        errors.append("answer contains a URL")
    if not validate_no_advice(answer):
        errors.append("answer contains advice language")
    if case.contains_any and not any(token in answer.lower() for token in case.contains_any):
        errors.append(f"answer lacks {case.contains_any!r}")
    if json.dumps(body).count("http") != 1:
        errors.append("response does not contain exactly one link")
    if case.secret and case.secret in json.dumps(body):
        errors.append("PII leaked into the response")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--timeout", type=float, default=60.0)
    args = parser.parse_args(argv)

    try:
        with httpx.Client(base_url=args.base_url.rstrip("/"), timeout=args.timeout) as client:
            health = client.get("/api/health").json()
            sources = client.get("/api/sources").json()
            if health.get("status") != "ok":
                print("health endpoint is not ok", file=sys.stderr)
                return 1
            expected_date = manifest_date(health)
            if expected_date is None:
                print("/api/health has no last_ingest_at; run ./groww ingest", file=sys.stderr)
                return 1
            allowed = {entry["url"] for entry in sources["sources"]}

            results: list[dict[str, object]] = []
            for index, case in enumerate(CASES, start=1):
                try:
                    response = client.post("/api/chat", json={"message": case.question})
                    response.raise_for_status()
                    body = response.json()
                    errors = check(case, body, allowed, expected_date)
                except (httpx.HTTPError, ValueError, KeyError) as exc:
                    errors = [f"request failed: {exc}"]
                    body = {}

                status = "PASS" if not errors else "FAIL"
                print(f"{index:02d} [{status}] {case.label}")
                for error in errors:
                    print(f"      {error}")
                results.append(
                    {
                        "case": case.label,
                        "ok": not errors,
                        "type": body.get("type"),
                        "reason": body.get("reason"),
                        "intent": body.get("intent"),
                        "source_url": body.get("source_url"),
                        "last_updated": body.get("last_updated"),
                        "errors": errors,
                    }
                )
    except httpx.HTTPError as exc:
        print(f"could not reach {args.base_url}: {exc}", file=sys.stderr)
        print("start the API with ./groww dev first", file=sys.stderr)
        return 2

    ok = all(item["ok"] for item in results)
    out_dir = get_settings().data_dir / "drills"
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "demo.json"
    report_path.write_text(
        json.dumps(
            {
                "ok": ok,
                "base_url": args.base_url,
                "manifest_date": expected_date,
                "results": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n{sum(item['ok'] for item in results)}/{len(results)} passed")
    print(f"report: {report_path}")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
