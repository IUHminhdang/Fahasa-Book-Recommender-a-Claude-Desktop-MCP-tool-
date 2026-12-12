from __future__ import annotations

from pathlib import Path
from typing import Any

_IMAGE_HINTS = (".jpg", ".jpeg", ".png", ".webp", "/media/catalog/product")


def _is_image_url(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    url = value.strip()
    if not url.lower().startswith("http"):
        return False
    lower = url.lower()
    if lower.endswith(".html") or (".html?" in lower):
        return False
    return any(hint in lower for hint in _IMAGE_HINTS)


def _cdn_resize(url: str) -> str:
    """Fahasa CDN supports optional width hint."""
    url = url.strip()
    if "fife=" in url:
        return url
    sep = "&" if "?" in url else "?"
    return f"{url}{sep}fife=w800"


def resolve_book_cover(meta: dict[str, Any], fallback_path: Path) -> str:
    """
    Cover image for UI/MCP.

    Primary source: CSV column ``thumbnail`` (CDN image URL).
    Fallback when missing: ``CoverNotAvailable.jpg``.
    """
    thumbnail = meta.get("thumbnail")
    if _is_image_url(thumbnail):
        return _cdn_resize(str(thumbnail))

    return str(fallback_path.resolve())
