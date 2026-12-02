"""Ingest-manifest helpers shared by the API and Stage 5.

`last_updated` in every answer must come from the manifest (the newest
`fetched_at`), never from the wall clock during a normal request. The wall clock
is used only when the manifest is missing entirely (fresh clone before ingest).
"""

from __future__ import annotations

import json
from datetime import date, datetime
from typing import Any

from config.settings import Settings, get_settings


def read_manifest(settings: Settings | None = None) -> dict[str, Any]:
    settings = settings or get_settings()
    path = settings.data_dir / "manifest.json"
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def page_entries(settings: Settings | None = None) -> list[dict[str, Any]]:
    """Manifest page entries, tolerating the older list-only manifest shape."""
    manifest = read_manifest(settings)
    entries = manifest.get("pages", manifest) if "pages" in manifest else manifest
    if isinstance(entries, dict):
        entries = list(entries.values())
    if not isinstance(entries, list):
        return []
    return [entry for entry in entries if isinstance(entry, dict)]


def _as_datetime(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def last_ingest_at(settings: Settings | None = None) -> str | None:
    """Newest `fetched_at` in the manifest, ISO-8601. None before Phase 1."""
    stamps = [
        str(entry["fetched_at"])
        for entry in page_entries(settings)
        if entry.get("fetched_at")
    ]
    if not stamps:
        return None
    return max(stamps, key=_as_datetime)


def last_updated_date(settings: Settings | None = None) -> date:
    """Manifest date for `Last updated from sources`."""
    stamp = last_ingest_at(settings)
    if stamp:
        return _as_datetime(stamp).date()
    return date.today()


def page_last_updated(settings: Settings | None = None) -> dict[str, date]:
    """Per-URL manifest dates, used by GET /api/sources."""
    dates: dict[str, date] = {}
    for entry in page_entries(settings):
        url = entry.get("url")
        fetched_at = entry.get("fetched_at")
        if url and fetched_at:
            dates[str(url)] = _as_datetime(str(fetched_at)).date()
    return dates
