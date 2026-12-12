from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from app.evaluation.retrieval_modes import (
    retrieve_bm25_only,
    retrieve_hybrid,
    retrieve_semantic_only,
)

METHOD_LABELS = {
    "semantic": "semantic",
    "hybrid": "semantic_rerank_bm25",
    "bm25": "bm25",
}


def titles_from_hits(hits: list[dict[str, Any]], top_k: int) -> list[str]:
    titles: list[str] = []
    for hit in hits[:top_k]:
        meta = hit.get("metadata") or {}
        title = str(meta.get("title") or "").strip()
        titles.append(title)
    while len(titles) < top_k:
        titles.append("")
    return titles


def run_retrieval_for_prompts(
    prompts: list[str],
    *,
    chroma_dir: Path,
    bm25_path: Path,
    processed_csv: Path,
    model_name: str,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for i, prompt in enumerate(prompts, start=1):
        row: dict[str, Any] = {"prompt_id": i, "prompt": prompt.strip()}
        for method, retrieve_fn, kwargs in [
            ("semantic", retrieve_semantic_only, {"chroma_dir": chroma_dir, "model_name": model_name, "processed_csv": processed_csv}),
            ("hybrid", retrieve_hybrid, {"chroma_dir": chroma_dir, "model_name": model_name, "processed_csv": processed_csv}),
            ("bm25", retrieve_bm25_only, {"bm25_path": bm25_path, "processed_csv": processed_csv}),
        ]:
            hits = retrieve_fn(prompt, top_k=top_k, **kwargs)
            prefix = METHOD_LABELS[method]
            for rank, title in enumerate(titles_from_hits(hits, top_k), start=1):
                row[f"{prefix}_{rank}"] = title
        rows.append(row)
    return rows


def build_review_dataframe(rows: list[dict[str, Any]], top_k: int = 5) -> pd.DataFrame:
    columns = ["prompt_id", "prompt"]
    for method in ("semantic", "semantic_rerank_bm25", "bm25"):
        columns.extend(f"{method}_{r}" for r in range(1, top_k + 1))
    return pd.DataFrame(rows, columns=columns)


def export_manual_review_csv(
    prompts: list[str],
    output_path: Path,
    *,
    chroma_dir: Path,
    bm25_path: Path,
    processed_csv: Path,
    model_name: str = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
    top_k: int = 5,
) -> pd.DataFrame:
    rows = run_retrieval_for_prompts(
        prompts,
        chroma_dir=chroma_dir,
        bm25_path=bm25_path,
        processed_csv=processed_csv,
        model_name=model_name,
        top_k=top_k,
    )
    df = build_review_dataframe(rows, top_k=top_k)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    return df


def load_prompts_from_json(path: Path) -> list[str]:
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return [str(x).strip() for x in data if str(x).strip()]
    raise ValueError("Prompts JSON must be a list of strings")
