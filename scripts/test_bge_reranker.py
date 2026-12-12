from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.evaluation.retrieval_modes import retrieve_reranked, retrieve_semantic_only
from app.mcp_server.config import (
    DEFAULT_CANDIDATE_POOL_SIZE,
    DEFAULT_CHROMA_DIR,
    DEFAULT_FINAL_TOP_K,
    DEFAULT_MODEL,
    DEFAULT_PROCESSED_CSV,
    DEFAULT_RERANK_BATCH_SIZE,
)

QUERIES = [
    "sách học machine learning cho người mới",
    "sách deep learning bằng python",
    "sách khoa học dữ liệu",
    "sách trí tuệ nhân tạo",
]


def _rows(results: list[dict[str, Any]], *, limit: int = 10, include_rerank: bool = False) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for rank, item in enumerate(results[:limit], start=1):
        meta = item.get("metadata") or {}
        record = {
            "rank": rank,
            "product_code": str(meta.get("product_code") or item.get("doc_id") or ""),
            "title": meta.get("title") or "",
            "author": meta.get("author") or "",
            "category": meta.get("category_norm") or meta.get("category") or "",
            "score": float(item.get("score", 0.0)),
        }
        if include_rerank:
            record["retrieval_score"] = float(item.get("retrieval_score", item.get("score", 0.0)))
            record["rerank_score"] = float(item.get("rerank_score", item.get("score", 0.0)))
        records.append(record)
    return pd.DataFrame(records)


def _print_frame(title: str, frame: pd.DataFrame) -> None:
    print(title)
    if frame.empty:
        print("<no results>")
        return
    print(frame.to_string(index=False))
    print()


def compare_query(query: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    semantic_hits = retrieve_semantic_only(
        query=query,
        chroma_dir=DEFAULT_CHROMA_DIR,
        model_name=DEFAULT_MODEL,
        processed_csv=DEFAULT_PROCESSED_CSV,
        top_k=DEFAULT_CANDIDATE_POOL_SIZE,
    )
    reranked_hits = retrieve_reranked(
        query=query,
        chroma_dir=DEFAULT_CHROMA_DIR,
        model_name=DEFAULT_MODEL,
        processed_csv=DEFAULT_PROCESSED_CSV,
        top_k=DEFAULT_FINAL_TOP_K,
        candidate_k=DEFAULT_CANDIDATE_POOL_SIZE,
        batch_size=DEFAULT_RERANK_BATCH_SIZE,
    )
    return _rows(semantic_hits, limit=10), _rows(reranked_hits, limit=10, include_rerank=True)


def main() -> None:
    export_dir = ROOT_DIR / "data" / "exports"
    export_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict[str, Any]] = []
    for query in QUERIES:
        print("=" * 100)
        print(f"Query: {query}")
        semantic_top10, reranked_top10 = compare_query(query)

        _print_frame("Top 10 trước rerank", semantic_top10)
        _print_frame("Top 10 sau rerank", reranked_top10)

        semantic_titles = semantic_top10["title"].fillna("").tolist()
        reranked_titles = reranked_top10["title"].fillna("").tolist()
        summary_rows.append(
            {
                "query": query,
                "semantic_top1": semantic_titles[0] if semantic_titles else "",
                "reranked_top1": reranked_titles[0] if reranked_titles else "",
                "semantic_unique_titles": len(set(semantic_titles)),
                "reranked_unique_titles": len(set(reranked_titles)),
            }
        )

        combined = pd.concat(
            [
                semantic_top10.assign(stage="semantic_only"),
                reranked_top10.assign(stage="semantic_plus_bge_rerank"),
            ],
            ignore_index=True,
        )
        safe_name = " ".join(query.split())[:60].replace("/", "_")
        combined.to_csv(export_dir / f"bge_rerank_{safe_name}.csv", index=False, encoding="utf-8-sig")

    summary = pd.DataFrame(summary_rows)
    print("=" * 100)
    print("Summary")
    print(summary.to_string(index=False))
    summary.to_csv(export_dir / "bge_rerank_summary.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()