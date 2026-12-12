from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from app.filters.metadata_filter import apply_metadata_filters
from app.indexing.bm25_index import load_processed_df
from app.ranking.score_normalize import min_max_normalize
from app.retrieval.bm25_retriever import search_bm25
from app.retrieval.semantic_retriever import search_semantic


@dataclass
class HybridWeights:
    semantic: float = 0.55
    bm25: float = 0.35
    rating: float = 0.10


@dataclass
class HybridConfig:
    bm25_path: Path
    chroma_dir: Path
    model_name: str
    processed_csv: Path
    top_k: int = 10
    bm25_k: int = 50
    semantic_k: int = 50
    # Use default_factory to avoid mutable default instance shared across dataclass
    weights: HybridWeights = field(default_factory=HybridWeights)


def _distance_to_similarity(distance: float | None) -> float:
    if distance is None:
        return 0.0
    if distance < 0:
        return 1.0
    return 1.0 / (1.0 + distance)


def _rating_boost(value: Any) -> float:
    rating = pd.to_numeric(value, errors="coerce")
    if pd.isna(rating):
        return 0.0
    return max(0.0, min((float(rating) - 3.0) / 2.0, 1.0))


def _build_metadata_lookup(df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    metadata_by_id: dict[str, dict[str, Any]] = {}
    for _, row in df.iterrows():
        doc_id = str(row.get("product_code"))
        metadata_by_id[doc_id] = row.to_dict()
    return metadata_by_id


def _semantic_hit_id(hit: dict[str, Any]) -> str:
    meta = hit.get("metadata") or {}
    raw_id = hit.get("product_code") or hit.get("doc_id") or meta.get("product_code") or meta.get("doc_id")
    return str(raw_id) if raw_id is not None else ""


def hybrid_search(
    query: str,
    config: HybridConfig,
    filters: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    df = load_processed_df(config.processed_csv)
    df = apply_metadata_filters(df, filters)
    metadata_by_id = _build_metadata_lookup(df)

    bm25_hits = search_bm25(query, config.bm25_path, top_k=config.bm25_k)
    semantic_hits = search_semantic(
        query,
        config.chroma_dir,
        config.model_name,
        top_k=config.semantic_k,
    )

    bm25_scores = [hit["score"] for hit in bm25_hits]
    bm25_norm = min_max_normalize(bm25_scores)
    bm25_map = {
        hit["doc_id"]: bm25_norm[idx]
        for idx, hit in enumerate(bm25_hits)
        if hit["doc_id"] in metadata_by_id
    }

    semantic_sim = [_distance_to_similarity(hit["score"]) for hit in semantic_hits]
    semantic_norm = min_max_normalize(semantic_sim)
    semantic_map = {
        _semantic_hit_id(hit): semantic_norm[idx]
        for idx, hit in enumerate(semantic_hits)
        if _semantic_hit_id(hit) in metadata_by_id
    }

    merged_ids = set(bm25_map.keys()) | set(semantic_map.keys())
    outputs: list[dict[str, Any]] = []
    for doc_id in merged_ids:
        meta = metadata_by_id.get(doc_id)
        if not meta:
            continue
        bm25_score = bm25_map.get(doc_id, 0.0)
        semantic_score = semantic_map.get(doc_id, 0.0)
        rating_score = _rating_boost(meta.get("rating"))

        final_score = (
            config.weights.semantic * semantic_score
            + config.weights.bm25 * bm25_score
            + config.weights.rating * rating_score
        )

        outputs.append(
            {
                "doc_id": doc_id,
                "score": final_score,
                "semantic_score": semantic_score,
                "bm25_score": bm25_score,
                "rating_score": rating_score,
                "metadata": meta,
            }
        )

    outputs.sort(key=lambda x: x["score"], reverse=True)
    return outputs[: config.top_k]
