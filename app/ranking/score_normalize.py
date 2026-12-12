from __future__ import annotations

from typing import Iterable


def min_max_normalize(values: Iterable[float]) -> list[float]:
    items = list(values)
    if not items:
        return []
    min_val = min(items)
    max_val = max(items)
    if max_val == min_val:
        return [0.0 for _ in items]
    return [(v - min_val) / (max_val - min_val) for v in items]
