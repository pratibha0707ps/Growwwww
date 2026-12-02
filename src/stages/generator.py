"""STAGE 5 — Generation + answer guardrails.

Takes Stage 4 chunks, asks Groq for a JSON answer, validates it in code, and
falls back to a deterministic extractive answer when the model or its output is
unusable. Every response carries exactly one allowlisted source URL and the
manifest date.

Input:  RetrievalResult + last_updated date
Output: AnswerResponse

CLI:
    ./groww answer "What is the expense ratio of HDFC Flexi Cap Fund Direct Growth?"
    python -m src.stages.generator --query "..."
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import date
from pathlib import Path
from typing import Any, Protocol

import httpx
from pydantic import BaseModel, ValidationError

from config.corpus import allowed_urls, amc_page, page_by_url, require_allowed
from config.settings import Settings, get_settings
from src.guardrails.intent import detect_scheme, screen_input
from src.guardrails.refusals import refusal_response
from src.guardrails.validators import (
    split_sentences,
    validate_citation,
    validate_grounded_numbers,
    validate_no_advice,
    validate_no_urls,
    validate_sentence_count,
)
from src.models.schemas import AnswerResponse, RetrievalResult, RetrievedChunk

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
PROMPT_DIR = Path(__file__).resolve().parents[2] / "config" / "prompts"
MAX_EXTRACTIVE_CHARS = 300


class GenerationError(RuntimeError):
    """The provider or its payload was unusable."""


class LLMClient(Protocol):
    def complete(self, *, system: str, user: str, strict: bool = False) -> dict[str, Any]: ...


class LLMAnswer(BaseModel):
    refused: bool = False
    answer: str = ""
    source_url: str | None = None
    intent: str | None = None


# --------------------------------------------------------------------------- #
# Prompts / context
# --------------------------------------------------------------------------- #


def load_prompt(name: str) -> str:
    path = PROMPT_DIR / f"{name}.md"
    try:
        return path.read_text(encoding="utf-8")
    except OSError as exc:  # pragma: no cover - prompt files ship with the repo
        raise GenerationError(f"missing prompt: {path}") from exc


def build_context(chunks: list[RetrievedChunk]) -> str:
    return "\n\n".join(f"[SOURCE: {chunk.source_url}]\n{chunk.text}" for chunk in chunks)


def _user_prompt(query: str, context: str, *, strict: bool, reason: str | None) -> str:
    prompt = (
        "Context chunks (use only these):\n\n"
        f"{context}\n\n"
        f"Question: {query}\n\n"
        "Return the JSON object described by the system prompt. Do not add prose "
        "outside the JSON."
    )
    if strict:
        prompt += (
            "\n\nSTRICT RETRY: the previous response failed validation"
            f" ({reason or 'invalid answer'}). Re-read the context. Use ≤3 sentences, "
            "one source_url copied exactly from a [SOURCE: ...] value, no URL inside "
            "answer, and only numbers that appear verbatim in the context."
        )
    return prompt


# --------------------------------------------------------------------------- #
# Groq client
# --------------------------------------------------------------------------- #


class GroqClient:
    """Small OpenAI-compatible chat-completions client (JSON object mode)."""

    def __init__(
        self,
        api_key: str,
        model: str,
        *,
        timeout: float = 30.0,
        max_tokens: int = 220,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not api_key.strip():
            raise GenerationError("GROQ_API_KEY is not set")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.transport = transport

    @classmethod
    def from_settings(cls, settings: Settings) -> GroqClient:
        if not settings.groq_model_verified:
            raise GenerationError("GROQ_MODEL is not pinned/verified")
        api_key = (
            settings.groq_api_key.get_secret_value() if settings.groq_api_key else ""
        )
        return cls(
            api_key,
            settings.groq_model,
            timeout=settings.groq_timeout_seconds,
            max_tokens=settings.llm_max_tokens,
        )

    def complete(self, *, system: str, user: str, strict: bool = False) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": self.max_tokens,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        with httpx.Client(timeout=self.timeout, transport=self.transport) as client:
            response = client.post(
                GROQ_CHAT_URL,
                headers={"Authorization": f"Bearer {self.api_key}"},
                json=body,
            )
            # Some Groq models reject response_format. Retry once without it;
            # the prompt already demands JSON-only output.
            if response.status_code == 400 and "response_format" in response.text.lower():
                body.pop("response_format", None)
                response = client.post(
                    GROQ_CHAT_URL,
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json=body,
                )
            response.raise_for_status()
            payload = response.json()

        try:
            content = payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise GenerationError("Groq response is missing message content") from exc
        return _load_json(content)


def _load_json(content: str) -> dict[str, Any]:
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise GenerationError("model did not return JSON") from exc
    if not isinstance(payload, dict):
        raise GenerationError("model JSON is not an object")
    return payload


# --------------------------------------------------------------------------- #
# Response builders
# --------------------------------------------------------------------------- #


def _source_title(url: str, fallback: str = "") -> str:
    page = page_by_url(url)
    return page.title if page else fallback


def _first_sentence(text: str) -> str:
    sentences = split_sentences(text)
    first = sentences[0] if sentences else text.strip()
    if len(first) > MAX_EXTRACTIVE_CHARS:
        first = first[: MAX_EXTRACTIVE_CHARS - 3].rsplit(" ", 1)[0] + "..."
    return first


def not_in_sources_response(
    retrieval: RetrievalResult, last_updated: date, *, reason: str = "not_in_sources"
) -> AnswerResponse:
    url = retrieval.fallback_url or amc_page().url
    return refusal_response(
        "not_in_sources",
        last_updated,
        intent=retrieval.intent,
        url=url,
        reason=reason,
    )


def extractive_fallback(
    retrieval: RetrievalResult, last_updated: date, *, reason: str = "fallback"
) -> AnswerResponse:
    if not retrieval.chunks:
        return not_in_sources_response(retrieval, last_updated, reason=reason)

    chunk = retrieval.chunks[0]
    body = chunk.text.split("Text:", 1)[-1].strip()
    answer = _first_sentence(body)
    if not validate_sentence_count(answer):
        answer = _first_sentence(answer)
    return AnswerResponse(
        type="answer",
        answer=answer,
        source_url=require_allowed(chunk.source_url),
        source_title=_source_title(chunk.source_url, chunk.page_title),
        last_updated=last_updated,
        intent=retrieval.intent,
    )


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #


def _validate_model_answer(
    parsed: LLMAnswer,
    retrieval: RetrievalResult,
    *,
    max_sentences: int,
) -> tuple[bool, str | None]:
    answer = parsed.answer.strip()
    if not answer:
        return False, "empty_answer"
    if not validate_sentence_count(answer, max_sentences=max_sentences):
        return False, "too_many_sentences"
    if not validate_no_urls(answer):
        return False, "url_in_answer"
    if not parsed.source_url:
        return False, "missing_citation"
    if not validate_citation(parsed.source_url):
        return False, "citation_not_allowlisted"
    if parsed.source_url not in {chunk.source_url for chunk in retrieval.chunks}:
        return False, "citation_not_in_context"
    if not validate_no_advice(answer):
        return False, "advice_language"
    context = "\n".join(chunk.text for chunk in retrieval.chunks)
    if not validate_grounded_numbers(answer, context):
        return False, "ungrounded_number"
    return True, None


def _answer_response(
    parsed: LLMAnswer, retrieval: RetrievalResult, last_updated: date
) -> AnswerResponse:
    url = require_allowed(parsed.source_url or "")
    return AnswerResponse(
        type="answer",
        answer=parsed.answer.strip(),
        source_url=url,
        source_title=_source_title(url),
        last_updated=last_updated,
        intent=retrieval.intent or parsed.intent,
    )


def guard_response(
    response: AnswerResponse, retrieval: RetrievalResult
) -> AnswerResponse:
    """Final route-level check; never let an invalid answer leave the service."""
    allowlist = allowed_urls()
    if response.type == "refusal":
        valid = (
            validate_citation(response.source_url, allowlist)
            and validate_sentence_count(response.answer)
            and validate_no_advice(response.answer)
            and validate_no_urls(response.answer)
        )
        return response if valid else not_in_sources_response(retrieval, response.last_updated)

    context = "\n".join(chunk.text for chunk in retrieval.chunks)
    context_urls = {chunk.source_url for chunk in retrieval.chunks}
    valid = (
        validate_citation(response.source_url, allowlist)
        and response.source_url in context_urls
        and validate_sentence_count(response.answer)
        and validate_no_advice(response.answer)
        and validate_grounded_numbers(response.answer, context)
        and validate_no_urls(response.answer)
    )
    if valid:
        return response
    return extractive_fallback(retrieval, response.last_updated, reason="guardrail")


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #


def generate(
    query: str,
    retrieval: RetrievalResult,
    last_updated: date,
    *,
    client: LLMClient | None = None,
    settings: Settings | None = None,
) -> AnswerResponse:
    settings = settings or get_settings()

    # Stage 5 is also callable from the CLI, so input guardrails run here too.
    # The API runs them first (before retrieval) but they are cheap and pure.
    guard_kind = screen_input(query)
    if guard_kind:
        return refusal_response(
            guard_kind,
            last_updated,
            scheme=detect_scheme(query),
            intent=retrieval.intent,
        )

    if retrieval.below_threshold or not retrieval.chunks:
        return not_in_sources_response(retrieval, last_updated, reason="not_in_sources")

    if client is None:
        try:
            client = GroqClient.from_settings(settings)
        except GenerationError:
            return extractive_fallback(retrieval, last_updated, reason="provider_error")

    system = load_prompt("answer")
    context = build_context(retrieval.chunks)
    reason: str | None = None

    for attempt in range(2):
        strict = attempt == 1
        try:
            payload = client.complete(
                system=system,
                user=_user_prompt(query, context, strict=strict, reason=reason),
                strict=strict,
            )
        except Exception:  # noqa: BLE001 - provider failures always fall back
            return extractive_fallback(retrieval, last_updated, reason="provider_error")

        try:
            parsed = LLMAnswer.model_validate(payload)
        except ValidationError:
            reason = "invalid_json"
            continue

        if parsed.refused:
            return not_in_sources_response(retrieval, last_updated, reason="model_refused")

        ok, reason = _validate_model_answer(
            parsed, retrieval, max_sentences=settings.max_answer_sentences
        )
        if ok:
            return _answer_response(parsed, retrieval, last_updated)

    return extractive_fallback(retrieval, last_updated, reason=reason or "invalid_answer")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def main(argv: list[str] | None = None) -> int:
    from src.manifest import last_updated_date
    from src.stages.retriever import retrieve

    parser = argparse.ArgumentParser(
        prog="python -m src.stages.generator", description=__doc__
    )
    parser.add_argument("--query", required=True, help="question to answer")
    parser.add_argument("--k", type=int, default=None, help="retrieved chunks (default: config)")
    args = parser.parse_args(argv)

    settings = get_settings()
    retrieval = retrieve(args.query, k=args.k or settings.top_k)
    response = generate(args.query, retrieval, last_updated_date(settings))
    print(json.dumps(response.model_dump(mode="json"), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
