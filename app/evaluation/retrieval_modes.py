from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from app.filters.metadata_filter import apply_metadata_filters
from app.indexing.bm25_index import load_processed_df
from app.ranking.semantic_then_bge import chroma_then_bge_rerank
from app.ranking.semantic_then_bm25 import _extract_candidate_id, _find_match_row, chroma_then_bm25
from app.retrieval.bm25_retriever import search_bm25
from app.retrieval.semantic_retriever import search_semantic


def _row_passes_filters(row: pd.Series, df_filtered: pd.DataFrame) -> bool:
    return row.name in df_filtered.index


def _hit_from_row(row: pd.Series, score: float, doc_id: str) -> dict[str, Any]:
    return {
        "doc_id": doc_id,
        "score": float(score),
        "metadata": row.to_dict(),
    }


def retrieve_semantic_only(
    query: str,
    chroma_dir: Path,
    model_name: str,
    processed_csv: Path,
    top_k: int = 10,
    filters: dict[str, Any] | None = None,
    id_field: str = "product_code",
) -> list[dict[str, Any]]:
    fetch_k = top_k * 3 if filters else top_k
    sem_hits = search_semantic(query, chroma_dir, model_name, top_k=fetch_k)
    df_all = load_processed_df(processed_csv)
    df_filtered = apply_metadata_filters(df_all, filters) if filters else df_all

    outputs: list[dict[str, Any]] = []
    for hit in sem_hits:
        doc_id = _extract_candidate_id(hit, id_field)
        if not doc_id:
            continue
        row = _find_match_row(df_all, doc_id, id_field)
        if row.empty:
            continue
        if filters and not _row_passes_filters(row.iloc[0], df_filtered):
            continue
        meta = row.iloc[0]
        outputs.append(
            _hit_from_row(meta, hit.get("score", 0.0), str(meta.get("product_code", doc_id)))
        )
        if len(outputs) >= top_k:
            break
    return outputs


def retrieve_hybrid(
    query: str,
    chroma_dir: Path,
    model_name: str,
    processed_csv: Path,
    top_k: int = 10,
    filters: dict[str, Any] | None = None,
    candidate_k: int = 20,
) -> list[dict[str, Any]]:
    return chroma_then_bm25(
        query=query,
        chroma_dir=chroma_dir,
        model_name=model_name,
        processed_csv=processed_csv,
        candidate_k=max(candidate_k, top_k * 2),
        final_k=top_k,
        filters=filters,
    )


def retrieve_reranked(
    query: str,
    chroma_dir: Path,
    model_name: str,
    processed_csv: Path,
    top_k: int = 10,
    filters: dict[str, Any] | None = None,
    candidate_k: int = 50,
    batch_size: int = 16,
) -> list[dict[str, Any]]:
    return chroma_then_bge_rerank(
        query=query,
        chroma_dir=chroma_dir,
        model_name=model_name,
        processed_csv=processed_csv,
        candidate_k=max(candidate_k, top_k),
        final_k=top_k,
        filters=filters,
        batch_size=batch_size,
    )


def retrieve_bm25_only(
    query: str,
    bm25_path: Path,
    processed_csv: Path,
    top_k: int = 10,
    filters: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    fetch_k = min(top_k * 5, 200)
    bm25_hits = search_bm25(query, bm25_path, top_k=fetch_k)
    df_all = load_processed_df(processed_csv)
    df_filtered = apply_metadata_filters(df_all, filters) if filters else df_all

    outputs: list[dict[str, Any]] = []
    for hit in bm25_hits:
        doc_id = str(hit["doc_id"])
        row = df_all[df_all["doc_id"].astype(str) == doc_id]
        if row.empty:
            row = _find_match_row(df_all, doc_id, "doc_id")
        if row.empty:
            continue
        if filters and not _row_passes_filters(row.iloc[0], df_filtered):
            continue
        meta = row.iloc[0]
        outputs.append(_hit_from_row(meta, hit["score"], doc_id))
        if len(outputs) >= top_k:
            break
    return outputs
