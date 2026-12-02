"""Phase 6 UI gates: static shell is served, safe, and wired to the API."""

from __future__ import annotations

import re
from pathlib import Path

from fastapi.testclient import TestClient

from src.api.main import app
from src.models.schemas import DISCLAIMER

UI_DIR = Path(__file__).resolve().parents[1] / "ui"
HTML = (UI_DIR / "index.html").read_text(encoding="utf-8")
CSS = (UI_DIR / "styles.css").read_text(encoding="utf-8")
JS = (UI_DIR / "app.js").read_text(encoding="utf-8")

client = TestClient(app)


def test_root_serves_chat_shell() -> None:
    response = client.get("/")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "Groww MF FAQ" in response.text
    assert "Hi! Ask me anything factual about HDFC mutual fund schemes." in response.text
    assert DISCLAIMER in response.text
    assert 'id="transcript"' in response.text
    assert 'id="composer"' in response.text
    assert 'id="message"' in response.text
    assert 'maxlength="500"' in response.text
    assert 'aria-live="polite"' in response.text
    assert 'src="/static/app.js"' in response.text


def test_ui_assets_are_served() -> None:
    for path in ("/static/styles.css", "/static/app.js", "/static/favicon.svg"):
        response = client.get(path)
        assert response.status_code == 200, path
        assert response.text, path


def test_ui_has_content_security_policy() -> None:
    response = client.get("/")

    csp = response.headers["content-security-policy"]
    assert "default-src 'self'" in csp
    assert "frame-ancestors 'none'" in csp
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"


def test_ui_does_not_render_dynamic_html() -> None:
    forbidden = (
        "innerHTML",
        "outerHTML",
        "insertAdjacentHTML",
        "document.write",
        "new Function",
        "eval(",
    )
    for token in forbidden:
        assert token not in JS, token
    assert "createTextNode" not in JS
    assert "textContent" in JS


def test_citation_links_are_safe() -> None:
    assert 'rel = "noopener noreferrer"' in JS
    assert 'link.target = "_blank"' in JS
    assert "createCitation(data.source_url" in JS
    # Exactly one citation is appended per assistant message.
    assert JS.count("bubble.append(citation)") == 1


def test_error_state_offers_retry_and_keeps_its_focus() -> None:
    assert 'const retry = el("button", "retry-button", "Try again")' in JS
    assert "retry.focus()" in JS
    assert 'if (!els.transcript.querySelector(".message--error"))' in JS


def test_examples_and_sources_come_from_the_api() -> None:
    assert 'examples: "/api/examples"' in JS
    assert 'sources: "/api/sources"' in JS
    assert 'chat: "/api/chat"' in JS
    assert "renderExamples(data.examples)" in JS
    assert "state.allowlist" in JS


def test_layout_is_pinned_and_responsive() -> None:
    assert "grid-template-rows: auto minmax(0, 1fr) auto" in CSS
    assert "height: 100dvh" in CSS
    assert "@media (max-width: 768px)" in CSS
    assert "@media (max-width: 420px)" in CSS
    assert "bottom: calc(100% + 8px)" in CSS
    assert "overflow-y: auto" in CSS


def test_sources_panel_is_anchored_above_the_composer() -> None:
    assert HTML.index('id="sources-panel"') < HTML.index("</form>")
    assert 'aria-controls="sources-panel"' in HTML


def test_no_external_script_or_style_hosts() -> None:
    for match in re.findall(r'(?:src|href)="([^"]+)"', HTML):
        assert not match.startswith("http"), match


def test_api_info_still_exposed() -> None:
    response = client.get("/api/info")

    assert response.status_code == 200
    assert response.json()["chat"] == "/api/chat"
    assert response.json()["disclaimer"] == DISCLAIMER
