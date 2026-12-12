from __future__ import annotations

from typing import Any

import pandas as pd


def _contains_filter(series: pd.Series, needle: str) -> pd.Series:
    text = str(needle).strip().lower()
    if not text:
        return pd.Series(True, index=series.index)
    return series.fillna("").astype(str).str.lower().str.contains(text, regex=False)


def _coerce_bool(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "y"}:
        return True
    if text in {"false", "0", "no", "n"}:
        return False
    return None


def apply_metadata_filters(
    df: pd.DataFrame,
    filters: dict[str, Any] | None,
) -> pd.DataFrame:
    if not filters:
        return df

    result = df

    category = filters.get("category_norm")
    if category:
        result = result[result["category_norm"].astype(str) == str(category)]

    book_format = filters.get("book_format")
    if book_format:
        result = result[result["book_format"].astype(str) == str(book_format)]

    author_contains = filters.get("author_contains")
    if author_contains and "author" in result.columns:
        result = result[_contains_filter(result["author"], author_contains)]

    supplier_contains = filters.get("supplier_contains")
    if supplier_contains and "supplier" in result.columns:
        result = result[_contains_filter(result["supplier"], supplier_contains)]

    translator_contains = filters.get("translator_contains")
    if translator_contains and "translator" in result.columns:
        result = result[_contains_filter(result["translator"], translator_contains)]

    publisher_contains = filters.get("publisher_contains")
    if publisher_contains and "publisher" in result.columns:
        result = result[_contains_filter(result["publisher"], publisher_contains)]

    language = filters.get("language_norm")
    if language:
        result = result[result["language_norm"].astype(str) == str(language)]

    price_bucket = filters.get("price_bucket")
    if price_bucket:
        result = result[result["price_bucket"].astype(str) == str(price_bucket)]

    rating_bucket = filters.get("rating_bucket")
    if rating_bucket:
        result = result[result["rating_bucket"].astype(str) == str(rating_bucket)]

    pages_bucket = filters.get("pages_bucket")
    if pages_bucket:
        result = result[result["pages_bucket"].astype(str) == str(pages_bucket)]

    is_vietnamese = _coerce_bool(filters.get("is_vietnamese"))
    if is_vietnamese is not None:
        result = result[result["is_vietnamese"].astype(bool) == is_vietnamese]

    has_translator = _coerce_bool(filters.get("has_translator"))
    if has_translator is not None:
        result = result[result["has_translator"].astype(bool) == has_translator]

    min_rating = filters.get("rating_min")
    if min_rating is not None:
        result = result[pd.to_numeric(result["rating"], errors="coerce") >= float(min_rating)]

    min_price = filters.get("price_min")
    if min_price is not None:
        result = result[pd.to_numeric(result["price"], errors="coerce") >= float(min_price)]

    max_price = filters.get("price_max")
    if max_price is not None:
        result = result[pd.to_numeric(result["price"], errors="coerce") <= float(max_price)]

    year_min = filters.get("publish_year_min")
    if year_min is not None:
        result = result[pd.to_numeric(result["publish_year"], errors="coerce") >= float(year_min)]

    year_max = filters.get("publish_year_max")
    if year_max is not None:
        result = result[pd.to_numeric(result["publish_year"], errors="coerce") <= float(year_max)]

    age_min = filters.get("age_min")
    if age_min is not None and "age" in result.columns:
        result = result[pd.to_numeric(result["age"], errors="coerce") >= float(age_min)]

    age_max = filters.get("age_max")
    if age_max is not None and "age" in result.columns:
        result = result[pd.to_numeric(result["age"], errors="coerce") <= float(age_max)]

    pages_min = filters.get("pages_min")
    if pages_min is not None:
        result = result[pd.to_numeric(result["num_pages"], errors="coerce") >= float(pages_min)]

    pages_max = filters.get("pages_max")
    if pages_max is not None:
        result = result[pd.to_numeric(result["num_pages"], errors="coerce") <= float(pages_max)]

    return result
