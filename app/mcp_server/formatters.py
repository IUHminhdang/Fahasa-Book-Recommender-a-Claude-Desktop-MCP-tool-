from __future__ import annotations

from pathlib import Path
from typing import Any

from app.utils.book_cover import resolve_book_cover

_COVER_FALLBACK = Path(__file__).resolve().parents[2] / "data" / "CoverNotAvailable.jpg"


def _preview(text: Any, limit: int | None = None) -> str:
    if not isinstance(text, str):
        return ""
    text = text.strip()
    if not limit or limit <= 0:
        return text
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def format_book_record(meta: dict[str, Any], score: float | None = None) -> dict[str, Any]:
    """Normalize a book row for MCP / LLM consumption."""
    record: dict[str, Any] = {
        "product_code": meta.get("product_code"),
        "title": meta.get("title"),
        "author": meta.get("author"),
        "category": meta.get("category_norm") or meta.get("category"),
        "rating": meta.get("rating"),
        "price": meta.get("price"),
        "price_bucket": meta.get("price_bucket"),
        "language": meta.get("language_norm") or meta.get("language"),
        "supplier": meta.get("supplier"),
        "translator": meta.get("translator"),
        "publisher": meta.get("publisher"),
        "publish_year": meta.get("publish_year"),
        "num_pages": meta.get("num_pages"),
        "book_format": meta.get("book_format"),
        "cover_url": resolve_book_cover(meta, _COVER_FALLBACK),
        "product_url": meta.get("doc_id") or meta.get("source_url"),
        "description_preview": _preview(meta.get("description") or meta.get("embedding_text"), limit=None),
    }
    if score is not None:
        record["relevance_score"] = round(float(score), 4)
    return {k: v for k, v in record.items() if v is not None and v != ""}


def format_semantic_slim(results: list[dict[str, Any]], desc_limit: int | None = None) -> list[dict[str, Any]]:
    """Light payload after semantic step — enough for Claude to pick/filter next."""
    formatted: list[dict[str, Any]] = []
    for rank, item in enumerate(results, start=1):
        meta = item.get("metadata") or {}
        formatted.append(
            {
                "rank": rank,
                "product_code": str(meta.get("product_code") or ""),
                "title": meta.get("title"),
                "author": meta.get("author"),
                "category": meta.get("category_norm") or meta.get("category"),
                "description_preview": _preview(
                    meta.get("description") or meta.get("embedding_text"),
                    limit=desc_limit,
                ),
                "relevance_score": round(float(item.get("score", 0)), 4),
            }
        )
    return formatted


def format_search_results(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    formatted: list[dict[str, Any]] = []
    for rank, item in enumerate(results, start=1):
        meta = item.get("metadata") or {}
        score = item.get("rerank_score", item.get("score"))
        book = format_book_record(meta, score=score)
        book["rank"] = rank
        if "retrieval_score" in item:
            book["retrieval_score"] = round(float(item["retrieval_score"]), 4)
        if "rerank_score" in item:
            book["rerank_score"] = round(float(item["rerank_score"]), 4)
        formatted.append(book)
    return formatted


def format_reranked_slim(results: list[dict[str, Any]], desc_limit: int | None = None) -> list[dict[str, Any]]:
    formatted: list[dict[str, Any]] = []
    for rank, item in enumerate(results, start=1):
        meta = item.get("metadata") or {}
        formatted.append(
            {
                "rank": rank,
                "product_code": str(meta.get("product_code") or ""),
                "title": meta.get("title"),
                "author": meta.get("author"),
                "category": meta.get("category_norm") or meta.get("category"),
                "description_preview": _preview(
                    meta.get("description") or meta.get("embedding_text"),
                    limit=desc_limit,
                ),
                "retrieval_score": round(float(item.get("retrieval_score", item.get("score", 0))), 4),
                "rerank_score": round(float(item.get("rerank_score", item.get("score", 0))), 4),
            }
        )
    return formatted
