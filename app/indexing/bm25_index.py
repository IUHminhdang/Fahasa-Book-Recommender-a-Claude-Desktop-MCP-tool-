from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import re

import pandas as pd
from rank_bm25 import BM25Okapi


@dataclass
class BM25Index:
    bm25: BM25Okapi
    doc_ids: list[str]


def simple_tokenize(text: str) -> list[str]:
    text = text.lower()
    tokens = re.findall(r"\w+", text, flags=re.UNICODE)
    return tokens


def build_bm25_index(df: pd.DataFrame, text_col: str = "bm25_text") -> BM25Index:
    if text_col not in df.columns:
        raise ValueError(f"Missing column: {text_col}")
    if "doc_id" not in df.columns:
        raise ValueError("Missing column: doc_id")

    texts = df[text_col].fillna("").astype(str).tolist()
    doc_ids = df["doc_id"].astype(str).tolist()
    tokenized = [simple_tokenize(t) for t in texts]
    bm25 = BM25Okapi(tokenized)
    return BM25Index(bm25=bm25, doc_ids=doc_ids)


def save_bm25(index: BM25Index, path: Path) -> None:
    payload = {"doc_ids": index.doc_ids, "bm25": index.bm25}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        import pickle
        pickle.dump(payload, f)


def load_bm25(path: Path) -> BM25Index:
    with path.open("rb") as f:
        import pickle
        payload = pickle.load(f)
    return BM25Index(bm25=payload["bm25"], doc_ids=payload["doc_ids"])


def load_processed_df(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)
