"""FastAPI application entrypoint.

Run: ./groww dev  (uvicorn src.api.main:app --reload --port 8000)
"""

from __future__ import annotations

import re
import uuid
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from config.settings import get_settings
from src.api.routes import router
from src.models.schemas import DISCLAIMER

UI_DIR = Path(__file__).resolve().parents[2] / "ui"
REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")

app = FastAPI(
    title="Groww Mutual Fund FAQ Assistant",
    description=f"HDFC Mutual Fund facts only. {DISCLAIMER}",
    version="0.7.0",
)

app.include_router(router)
app.mount("/static", StaticFiles(directory=UI_DIR), name="static")

UI_CSP = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self'; "
    "img-src 'self' data:; "
    "connect-src 'self'; "
    "base-uri 'none'; "
    "form-action 'self'; "
    "frame-ancestors 'none'"
)


@app.middleware("http")
async def request_context(request: Request, call_next):
    incoming = request.headers.get("X-Request-ID", "")
    request_id = incoming if REQUEST_ID_RE.fullmatch(incoming) else uuid.uuid4().hex[:12]
    request.state.request_id = request_id
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("X-Frame-Options", "DENY")
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Content-Security-Policy"] = UI_CSP
    return response


@app.get("/", include_in_schema=False)
def root() -> FileResponse:
    """Serve the Phase 6 chat shell."""
    return FileResponse(UI_DIR / "index.html", media_type="text/html")


@app.get("/ui", include_in_schema=False)
def ui_redirect() -> RedirectResponse:
    return RedirectResponse(url="/", status_code=307)


@app.get("/api/info", include_in_schema=False)
def info() -> dict[str, str]:
    """Service metadata (the root path is the UI)."""
    settings = get_settings()
    return {
        "service": "groww-mf-faq",
        "status": "ok",
        "health": "/api/health",
        "chat": "/api/chat",
        "sources": "/api/sources",
        "examples": "/api/examples",
        "metrics": "/api/metrics",
        "disclaimer": DISCLAIMER,
        "groq_model_verified": str(settings.groq_model_verified).lower(),
    }
