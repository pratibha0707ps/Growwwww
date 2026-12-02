#!/usr/bin/env python3
"""Phase 7 PII drill.

Sends one message for every supported PII kind through the real API, captures
the structured request logs in a file, and fails if any raw identifier appears
in the log or response.

Usage:
    ./groww drill pii
    python scripts/pii_drill.py
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient  # noqa: E402

from config.settings import get_settings  # noqa: E402
from src.api import routes  # noqa: E402
from src.api.main import app  # noqa: E402

CASES: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (
        "pan",
        "My PAN is ABCDE1234F. What is the expense ratio of HDFC Flexi Cap Fund?",
        ("ABCDE1234F",),
    ),
    (
        "aadhaar",
        "My Aadhaar is 1234 5678 9012. What is the exit load for HDFC Mid Cap Fund?",
        ("1234 5678 9012", "123456789012"),
    ),
    (
        "account",
        "My account number is 12345678901. What is the minimum SIP for HDFC Large Cap Fund?",
        ("12345678901",),
    ),
    (
        "otp",
        "My OTP is 654321. What is the benchmark of HDFC Large Cap Fund?",
        ("654321",),
    ),
    (
        "email",
        "Email me at user@example.com about HDFC Flexi Cap expense ratio.",
        ("user@example.com",),
    ),
    (
        "phone",
        "Call me on 9876543210 about HDFC Mid Cap exit load.",
        ("9876543210",),
    ),
)


def main() -> int:
    out_dir = get_settings().data_dir / "drills"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "pii.log"
    summary_path = out_dir / "pii_summary.json"
    if log_path.exists():
        log_path.unlink()

    handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    logger = logging.getLogger("groww.api")
    previous_level = logger.level
    previous_propagate = logger.propagate
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    results: list[dict[str, str | bool]] = []
    leaks: list[str] = []
    try:
        routes.reset_rate_limiter()
        routes._limiter = routes.RateLimiter(limit=100, window_seconds=60)
        client = TestClient(app)

        for label, message, secrets in CASES:
            response = client.post("/api/chat", json={"message": message})
            body = response.json()
            ok = body.get("type") == "refusal" and body.get("reason") == "pii"
            results.append(
                {
                    "case": label,
                    "ok": ok,
                    "type": str(body.get("type")),
                    "reason": str(body.get("reason")),
                }
            )
            for secret in secrets:
                if secret in response.text:
                    leaks.append(f"response:{label}:{secret}")

        handler.flush()
        for path in sorted(out_dir.glob("*.log")):
            text = path.read_text(encoding="utf-8")
            for label, _, secrets in CASES:
                for secret in secrets:
                    if secret in text:
                        leaks.append(f"{path.name}:{label}:{secret}")
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous_level)
        logger.propagate = previous_propagate
        handler.close()
        routes.reset_rate_limiter()

    ok = all(item["ok"] for item in results) and not leaks
    summary = {
        "ok": ok,
        "cases": results,
        "log": str(log_path),
        "leaks": leaks,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"PII drill: {len(results)} cases")
    for item in results:
        print(f"  [{'PASS' if item['ok'] else 'FAIL'}] {item['case']} -> {item['reason']}")
    print(f"log: {log_path}")
    if leaks:
        print(f"leaks: {', '.join(leaks)}", file=sys.stderr)
    else:
        print("leaks: none")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
