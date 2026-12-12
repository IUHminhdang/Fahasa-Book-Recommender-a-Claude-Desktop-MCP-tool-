from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from app.indexing.bm25_index import load_processed_df

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_PROCESSED_CSV = ROOT_DIR / "data" / "processed" / "books_processed.csv"

_CACHE: dict[str, Any] | None = None


def _sorted_unique(series: pd.Series) -> list[str]:
    return sorted(v for v in series.dropna().astype(str).unique() if v and v != "nan")


def get_filter_options(csv_path=DEFAULT_PROCESSED_CSV) -> dict[str, Any]:
    global _CACHE
    if _CACHE is not None:
        return _CACHE

    df = load_processed_df(csv_path)
    years = pd.to_numeric(df["publish_year"], errors="coerce").dropna()
    pages = pd.to_numeric(df["num_pages"], errors="coerce").dropna()
    prices = pd.to_numeric(df["price"], errors="coerce").dropna()

    # Clip obvious bad years while keeping usable slider bounds
    years_clean = years[(years >= 1900) & (years <= 2100)]

    _CACHE = {
        "categories": ["All"] + _sorted_unique(df.get("category_norm", pd.Series([]))),
        "price_buckets": ["All"] + _sorted_unique(df.get("price_bucket", pd.Series([]))),
        "languages": ["All"] + _sorted_unique(df.get("language_norm", pd.Series([]))),
        "book_formats": ["All"] + _sorted_unique(df.get("book_format", pd.Series([]))),
        "publish_year": {
            "min": 0,
            "max": int(years_clean.max()) if not years_clean.empty else 2026,
            "data_min": int(years_clean.min()) if not years_clean.empty else 1990,
        },
        "num_pages": {
            "min": int(pages.min()) if not pages.empty else 1,
            "max": int(min(pages.max(), 5000)) if not pages.empty else 2000,
        },
        "price_vnd": {
            "min": int(prices.min()) if not prices.empty else 0,
            "max": int(prices.max()) if not prices.empty else 6_000_000,
        },
    }
    return _CACHE
