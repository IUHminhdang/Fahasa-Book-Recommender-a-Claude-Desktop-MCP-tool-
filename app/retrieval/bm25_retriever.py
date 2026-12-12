from __future__ import annotations

from pathlib import Path
from typing import Any
import re

import pandas as pd
from rank_bm25 import BM25Okapi

from app.indexing.bm25_index import load_bm25, simple_tokenize


def search_bm25(
    query: str,
    bm25_path: Path,
    top_k: int = 10,
) -> list[dict[str, Any]]:
    index = load_bm25(bm25_path)
    tokens = simple_tokenize(query)
    scores = index.bm25.get_scores(tokens)

    ranked = sorted(
        enumerate(scores),
        key=lambda x: x[1],
        reverse=True,
    )[:top_k]

    results = []
    for idx, score in ranked:
        results.append({"doc_id": index.doc_ids[idx], "score": float(score)})
    return results
