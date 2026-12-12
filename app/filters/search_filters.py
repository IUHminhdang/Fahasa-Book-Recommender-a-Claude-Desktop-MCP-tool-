from __future__ import annotations

from typing import Any


def _is_all(value: str | None) -> bool:
    if value is None:
        return True
    return str(value).strip().lower() in {"", "all", "any"}


def _non_empty(value: str | None) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def build_search_filters(
    *,
    category: str = "All",
    rating_min: float = 0.0,
    price_bucket: str = "All",
    price_min: float = 0.0,
    price_max: float = 0.0,
    author: str = "",
    supplier: str = "",
    translator: str = "",
    publisher: str = "",
    language: str = "All",
    book_format: str = "All",
    publish_year_min: float = 0.0,
    publish_year_max: float = 0.0,
    pages_min: float = 0.0,
    pages_max: float = 0.0,
) -> dict[str, Any] | None:
    """Build metadata filter dict for apply_metadata_filters / chroma_then_bm25."""
    filters: dict[str, Any] = {}

    if not _is_all(category):
        filters["category_norm"] = str(category).strip()

    if rating_min and float(rating_min) > 0:
        filters["rating_min"] = float(rating_min)

    if not _is_all(price_bucket):
        filters["price_bucket"] = str(price_bucket).strip()

    if price_min and float(price_min) > 0:
        filters["price_min"] = float(price_min)
    if price_max and float(price_max) > 0:
        filters["price_max"] = float(price_max)

    if text := _non_empty(author):
        filters["author_contains"] = text
    if text := _non_empty(supplier):
        filters["supplier_contains"] = text
    if text := _non_empty(translator):
        filters["translator_contains"] = text
    if text := _non_empty(publisher):
        filters["publisher_contains"] = text

    if not _is_all(language):
        filters["language_norm"] = str(language).strip()

    if not _is_all(book_format):
        filters["book_format"] = str(book_format).strip()

    if publish_year_min and float(publish_year_min) > 0:
        filters["publish_year_min"] = float(publish_year_min)
    if publish_year_max and float(publish_year_max) > 0:
        filters["publish_year_max"] = float(publish_year_max)

    if pages_min and float(pages_min) > 0:
        filters["pages_min"] = float(pages_min)
    if pages_max and float(pages_max) > 0:
        filters["pages_max"] = float(pages_max)

    return filters or None
