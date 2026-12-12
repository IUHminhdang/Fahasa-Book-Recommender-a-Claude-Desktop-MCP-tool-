from __future__ import annotations

from typing import Any

import pandas as pd

from app.filters.metadata_filter import apply_metadata_filters


def filter_search_hits(
    hits: list[dict[str, Any]],
    filters: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Apply metadata filters after semantic/hybrid retrieval (not during Chroma query)."""
    if not filters or not hits:
        return hits

    kept: list[dict[str, Any]] = []
    for hit in hits:
        meta = hit.get("metadata") or {}
        row_df = pd.DataFrame([meta])
        if not apply_metadata_filters(row_df, filters).empty:
            kept.append(hit)
    return kept
