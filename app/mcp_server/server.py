from __future__ import annotations

import json
import sys
from contextlib import asynccontextmanager
from io import TextIOWrapper
from typing import Any, cast

import anyio
import mcp.types as types
import pandas as pd
from mcp.server.fastmcp import FastMCP
from mcp.shared.message import SessionMessage
from anyio.streams.memory import MemoryObjectReceiveStream, MemoryObjectSendStream

from app.filters.filter_options import get_filter_options
from app.filters.post_filter import filter_search_hits
from app.filters.search_filters import build_search_filters
from app.indexing.bm25_index import load_processed_df
from app.mcp_server.config import (
    DEFAULT_CANDIDATE_POOL_SIZE,
    DEFAULT_CHROMA_DIR,
    DEFAULT_FINAL_TOP_K,
    DEFAULT_MODEL,
    DEFAULT_PROCESSED_CSV,
    DEFAULT_RERANK_BATCH_SIZE,
)
from app.mcp_server.formatters import (
    format_book_record,
    format_reranked_slim,
    format_search_results,
)
from app.ranking.semantic_then_bge import chroma_then_bge_rerank
from app.ranking.bge_reranker import get_default_reranker

mcp = FastMCP(
    "fhs-book-recommender",
    instructions=(
        "Two-step book search for Vietnamese catalog.\n"
        "1) semantic_search(query, candidate_pool_size=50, top_k=10, batch_size=16) — Chroma semantic retrieval followed by BGE reranking. Returns slim list + product_code + retrieval_score + rerank_score.\n"
        "2) filter_books(product_codes, author=..., price_min=..., ...) — narrow results by metadata.\n"
        "Text fields (author, publisher, translator, supplier) match case-insensitively (lowercase contains).\n"
        "Use 0 for numeric mins/maxes to disable that bound."
    ),
)

_BOOKS_DF: pd.DataFrame | None = None


@asynccontextmanager
async def _stdio_server_ignore_blank_lines(
    stdin: anyio.AsyncFile[str] | None = None,
    stdout: anyio.AsyncFile[str] | None = None,
):
    if not stdin:
        stdin = anyio.wrap_file(TextIOWrapper(sys.stdin.buffer, encoding="utf-8", errors="replace"))
    if not stdout:
        stdout = anyio.wrap_file(TextIOWrapper(sys.stdout.buffer, encoding="utf-8"))

    read_stream: MemoryObjectReceiveStream[SessionMessage | Exception]
    read_stream_writer: MemoryObjectSendStream[SessionMessage | Exception]

    write_stream: MemoryObjectSendStream[SessionMessage]
    write_stream_reader: MemoryObjectReceiveStream[SessionMessage]

    read_stream_writer, read_stream = anyio.create_memory_object_stream(0)
    write_stream, write_stream_reader = anyio.create_memory_object_stream(0)

    async def stdin_reader():
        try:
            async with read_stream_writer:
                async for line in stdin:
                    if not line or not line.strip():
                        continue
                    try:
                        message = types.JSONRPCMessage.model_validate_json(line)
                    except Exception as exc:
                        await read_stream_writer.send(exc)
                        continue

                    await read_stream_writer.send(SessionMessage(message))
        except anyio.ClosedResourceError:  # pragma: no cover
            await anyio.sleep(0)

    async def stdout_writer():
        try:
            async with write_stream_reader:
                async for session_message in write_stream_reader:
                    payload = session_message.message.model_dump_json(by_alias=True, exclude_none=True)
                    await stdout.write(payload + "\n")
                    await stdout.flush()
        except anyio.ClosedResourceError:  # pragma: no cover
            await anyio.sleep(0)

    async with anyio.create_task_group() as tg:
        tg.start_soon(stdin_reader)
        tg.start_soon(stdout_writer)
        yield read_stream, write_stream


def _books_df() -> pd.DataFrame:
    global _BOOKS_DF
    if _BOOKS_DF is None:
        _BOOKS_DF = load_processed_df(DEFAULT_PROCESSED_CSV)
    return _BOOKS_DF


@mcp.tool()
def health_check() -> dict[str, Any]:
    """Verify retrieval artifacts exist before searching."""
    return {
        "status": "ok" if DEFAULT_CHROMA_DIR.is_dir() and DEFAULT_PROCESSED_CSV.is_file() else "degraded",
        "chroma_dir": str(DEFAULT_CHROMA_DIR),
        "chroma_exists": DEFAULT_CHROMA_DIR.is_dir(),
        "processed_csv": str(DEFAULT_PROCESSED_CSV),
        "processed_csv_exists": DEFAULT_PROCESSED_CSV.is_file(),
        "model": DEFAULT_MODEL,
        "book_count": len(_books_df()),
    }


@mcp.tool()
def list_filter_options() -> str:
    """List categories, languages, book formats, price buckets, and numeric ranges for filter_books."""
    return json.dumps(get_filter_options(DEFAULT_PROCESSED_CSV), ensure_ascii=False)


@mcp.tool()
def semantic_search(
    query: str,
    top_k: int = DEFAULT_FINAL_TOP_K,
    candidate_pool_size: int = DEFAULT_CANDIDATE_POOL_SIZE,
    batch_size: int = DEFAULT_RERANK_BATCH_SIZE,
) -> str:
    """
    Step 1 — Search by meaning only (Chroma + BGE rerank). No metadata filters.

    Send only the user's semantic intent, e.g. "sach ve chien tranh".
    Returns product_code, title, author, short description, retrieval_score, rerank_score.
    """
    if not query or not query.strip():
        return json.dumps({"error": "query must not be empty", "results": []}, ensure_ascii=False)

    top_k = max(1, min(int(top_k), 30))
    candidate_pool_size = max(top_k, min(int(candidate_pool_size), 200))
    batch_size = max(1, min(int(batch_size), 64))
    hits = chroma_then_bge_rerank(
        query=query,
        chroma_dir=DEFAULT_CHROMA_DIR,
        model_name=DEFAULT_MODEL,
        processed_csv=DEFAULT_PROCESSED_CSV,
        candidate_k=candidate_pool_size,
        final_k=top_k,
        filters=None,
        batch_size=batch_size,
    )

    payload = {
        "query": query.strip(),
        "count": len(hits),
        "candidate_pool_size": candidate_pool_size,
        "final_top_k": top_k,
        "batch_size": batch_size,
        "results": format_reranked_slim(hits),
        "next_step": "Call filter_books(product_codes=[...], author=..., ...) to apply metadata filters if needed.",
    }
    return json.dumps(payload, ensure_ascii=False)


@mcp.tool()
def filter_books(
    product_codes: list[str],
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
) -> str:
    """
    Step 2 — Filter books by metadata after semantic_search.

    Pass product_codes from semantic_search results.
    author/publisher/translator/supplier: case-insensitive substring (lowercase compare).
    """
    codes = [str(c).strip() for c in product_codes if str(c).strip()]
    if not codes:
        return json.dumps({"error": "product_codes must not be empty", "results": []}, ensure_ascii=False)

    filters = build_search_filters(
        category=category,
        rating_min=rating_min,
        price_bucket=price_bucket,
        price_min=price_min,
        price_max=price_max,
        author=author,
        supplier=supplier,
        translator=translator,
        publisher=publisher,
        language=language,
        book_format=book_format,
        publish_year_min=publish_year_min,
        publish_year_max=publish_year_max,
        pages_min=pages_min,
        pages_max=pages_max,
    )

    df = _books_df()
    subset = df[df["product_code"].astype(str).isin(codes)]
    if subset.empty:
        return json.dumps(
            {"error": "no books matched product_codes", "results": []},
            ensure_ascii=False,
        )

    hits: list[dict[str, Any]] = [
        {"doc_id": str(row["product_code"]), "score": 0.0, "metadata": cast(dict[str, Any], row.to_dict())}
        for _, row in subset.iterrows()
    ]
    filtered_hits = filter_search_hits(hits, filters)

    payload = {
        "input_count": len(codes),
        "filters": filters,
        "count": len(filtered_hits),
        "results": format_search_results(filtered_hits),
    }
    return json.dumps(payload, ensure_ascii=False)


@mcp.tool()
def get_book_detail(product_code: str) -> str:
    """Get full metadata for one book by product_code (ISBN/barcode)."""
    code = str(product_code).strip()
    if not code:
        return json.dumps({"error": "product_code is required"}, ensure_ascii=False)

    df = _books_df()
    match = df[df["product_code"].astype(str) == code]
    if match.empty:
        return json.dumps(
            {"error": f"book not found for product_code={code}"},
            ensure_ascii=False,
        )

    meta = cast(dict[str, Any], match.iloc[0].to_dict())
    return json.dumps(format_book_record(meta), ensure_ascii=False)


def main() -> None:
    get_default_reranker()

    async def _run() -> None:
        async with _stdio_server_ignore_blank_lines() as (read_stream, write_stream):
            await mcp._mcp_server.run(  # noqa: SLF001
                read_stream,
                write_stream,
                mcp._mcp_server.create_initialization_options(),  # noqa: SLF001
            )

    anyio.run(_run)


if __name__ == "__main__":
    main()
