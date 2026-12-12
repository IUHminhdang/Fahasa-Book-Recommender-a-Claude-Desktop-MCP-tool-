from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List
import re

import pandas as pd
from rank_bm25 import BM25Okapi

from app.retrieval.semantic_retriever import search_semantic
from app.indexing.bm25_index import simple_tokenize, load_processed_df


def _find_match_row(
    df: pd.DataFrame,
    candidate_id: str,
    id_field: str,
) -> pd.DataFrame:
    if id_field in df.columns:
        match = df[df[id_field].astype(str) == candidate_id]
        if not match.empty:
            return match

    if "product_code" in df.columns:
        match = df[df["product_code"].astype(str) == candidate_id]
        if not match.empty:
            return match

    if "thumbnail" in df.columns:
        match = df[df["thumbnail"].astype(str) == candidate_id]
        if not match.empty:
            return match

    if "doc_id" in df.columns:
        match = df[df["doc_id"].astype(str) == candidate_id]
        if not match.empty:
            return match

    return df.iloc[0:0]


def _extract_candidate_id(hit: dict[str, Any], id_field: str) -> str:
    meta = hit.get("metadata") or {}
    raw_id = meta.get(id_field) or meta.get("product_code") or hit.get("doc_id")
    if raw_id:
        raw_id = str(raw_id)
        if raw_id.isdigit():
            return raw_id

    page = hit.get("page_content") or ""
    match = re.search(r"\b\d{10,14}\b", page)
    if match:
        return match.group(0)

    return str(raw_id) if raw_id is not None else ""


def chroma_then_bm25(
    query: str,
    chroma_dir: Path,
    model_name: str,
    processed_csv: Path,
    candidate_k: int = 20,
    final_k: int = 10,
    filters: Dict[str, Any] | None = None,
    id_field: str = "product_code",
) -> List[Dict[str, Any]]:
    """
    Retrieve candidates with Chroma (semantic) then rerank those candidates using BM25

    Returns a list of dicts with keys: doc_id, score, metadata
    """
    sem_hits = search_semantic(query, chroma_dir, model_name, top_k=candidate_k)

    # load processed df and apply optional metadata filters (after matching)
    df_all = load_processed_df(processed_csv)
    df_filtered = df_all
    if filters:
        try:
            from app.filters.metadata_filter import apply_metadata_filters

            df_filtered = apply_metadata_filters(df_all, filters)
        except Exception:
            # if filter util not available or fails, ignore and proceed
            df_filtered = df_all

    candidates: list[dict[str, Any]] = []
    texts: list[list[str]] = []
    doc_ids: list[str] = []

    for hit in sem_hits:
        doc_id = _extract_candidate_id(hit, id_field)
        if not doc_id:
            continue
        row = _find_match_row(df_all, doc_id, id_field)
        if row.empty:
            continue
        if filters and row.index[0] not in df_filtered.index:
            continue
        text = str(row.iloc[0].get("bm25_text", ""))
        tokenized = simple_tokenize(text)
        if not tokenized:
            continue
        candidates.append({"doc_id": doc_id, "metadata": row.iloc[0].to_dict()})
        texts.append(tokenized)
        doc_ids.append(doc_id)

    if not texts:
        return []

    bm25 = BM25Okapi(texts)
    q_tokens = simple_tokenize(query)
    scores = bm25.get_scores(q_tokens)

    ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:final_k]

    outputs: list[dict[str, Any]] = []
    for idx, score in ranked:
        outputs.append({"doc_id": doc_ids[idx], "score": float(score), "metadata": candidates[idx]["metadata"]})

    return outputs
