from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

from app.filters.metadata_filter import apply_metadata_filters
from app.indexing.bm25_index import load_processed_df
from app.ranking.bge_reranker import build_rerank_document, get_default_reranker
from app.ranking.semantic_then_bm25 import _extract_candidate_id, _find_match_row
from app.retrieval.semantic_retriever import search_semantic


def chroma_then_bge_rerank(
    query: str,
    chroma_dir: Path,
    model_name: str,
    processed_csv: Path,
    candidate_k: int = 50,
    final_k: int = 10,
    filters: dict[str, Any] | None = None,
    id_field: str = "product_code",
    batch_size: int = 16,
) -> list[dict[str, Any]]:
    query = query.strip()
    if not query:
        return []

    t_retrieve = time.time()
    sem_hits = search_semantic(query, chroma_dir, model_name, top_k=candidate_k)
    retrieve_time = time.time() - t_retrieve

    df_all = load_processed_df(processed_csv)
    df_filtered = apply_metadata_filters(df_all, filters) if filters else df_all

    candidates: list[dict[str, Any]] = []
    documents: list[str] = []
    for hit in sem_hits:
        doc_id = _extract_candidate_id(hit, id_field)
        if not doc_id:
            continue

        row = _find_match_row(df_all, doc_id, id_field)
        if row.empty:
            continue

        row_index = row.index[0]
        if filters and row_index not in df_filtered.index:
            continue

        meta = row.iloc[0].to_dict()
        retrieval_score = float(hit.get("score", 0.0))
        candidates.append(
            {
                "doc_id": str(doc_id),
                "retrieval_score": retrieval_score,
                "metadata": meta,
            }
        )
        documents.append(build_rerank_document(meta))

    if not candidates:
        print(
            f"[fhs][rerank] Retrieved: 0 docs | Reranked: 0 docs | Device: n/a | Retrieve time: {retrieve_time:.2f}s | Rerank time: 0.00s",
            file=sys.stderr,
            flush=True,
        )
        return []

    reranker = get_default_reranker()
    t_rerank = time.time()
    rerank_scores = reranker.score_pairs(query, documents, batch_size=batch_size)
    rerank_time = time.time() - t_rerank

    scored_candidates = []
    for item, rerank_score in zip(candidates, rerank_scores):
        scored_candidates.append(
            {
                **item,
                "score": float(rerank_score),
                "rerank_score": float(rerank_score),
            }
        )

    ranked = sorted(scored_candidates, key=lambda item: item["rerank_score"], reverse=True)[: max(1, int(final_k))]

    print(
        f"[fhs][rerank] Retrieved: {len(candidates)} docs | Reranked: {len(scored_candidates)} docs | Device: {reranker.device} | Retrieve time: {retrieve_time:.2f}s | Rerank time: {rerank_time:.2f}s",
        file=sys.stderr,
        flush=True,
    )

    outputs: list[dict[str, Any]] = []
    for rank, item in enumerate(ranked, start=1):
        outputs.append(
            {
                "rank": rank,
                "doc_id": item["doc_id"],
                "score": item["rerank_score"],
                "retrieval_score": item["retrieval_score"],
                "rerank_score": item["rerank_score"],
                "metadata": item["metadata"],
            }
        )
    return outputs


def retrieve_semantic_candidates(
    query: str,
    chroma_dir: Path,
    model_name: str,
    candidate_k: int = 50,
) -> list[dict[str, Any]]:
    return search_semantic(query, chroma_dir, model_name, top_k=candidate_k)