#!/usr/bin/env python3
"""Phase 0 exit gate: verify GROQ_MODEL exists in the live Groq model list.

Reads GROQ_API_KEY / GROQ_MODEL from the environment or the repo `.env`
(environment wins).

Usage:
    ./groww check-model          # verifies the pinned model
    ./groww check-model <id>     # verify a candidate before pinning it

Exit codes:
    0  requested model is live
    1  requested model is NOT live (or nothing pinned yet)
    2  missing API key / network or auth failure
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import httpx  # noqa: E402

from config.settings import MODEL_UNVERIFIED, get_settings  # noqa: E402

MODELS_URL = "https://api.groq.com/openai/v1/models"


def fetch_models(api_key: str) -> list[str]:
    response = httpx.get(
        MODELS_URL,
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=30.0,
    )
    response.raise_for_status()
    payload = response.json()
    return sorted(model["id"] for model in payload.get("data", []))


def main(argv: list[str]) -> int:
    settings = get_settings()

    api_key = settings.groq_api_key.get_secret_value() if settings.groq_api_key else ""
    if not api_key.strip():
        print("GROQ_API_KEY is not set in .env or the environment.", file=sys.stderr)
        return 2

    requested = (argv[1] if len(argv) > 1 else settings.groq_model).strip()

    try:
        models = fetch_models(api_key)
    except httpx.HTTPStatusError as exc:
        print(f"Groq API rejected the request: {exc.response.status_code}", file=sys.stderr)
        return 2
    except httpx.HTTPError as exc:
        print(f"Could not reach Groq: {exc}", file=sys.stderr)
        return 2

    print("Live Groq models:")
    for model in models:
        print(f"  - {model}")

    if not requested or requested == MODEL_UNVERIFIED:
        print(
            "\nNo GROQ_MODEL pinned yet. Pick an id above and set GROQ_MODEL in .env.",
            file=sys.stderr,
        )
        return 1

    if requested in models:
        print(f"\nOK: GROQ_MODEL={requested} is live.")
        return 0

    print(f"\nFAIL: GROQ_MODEL={requested} is not in the live model list.", file=sys.stderr)
    suggestions = [model for model in models if "qwen" in model.lower()]
    if suggestions:
        print(f"Qwen candidates: {', '.join(suggestions)}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
