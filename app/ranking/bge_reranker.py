from __future__ import annotations

import os
import threading
import sys
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

BGE_RERANKER_MODEL_ID = "BAAI/bge-reranker-v2-m3"

_LOCK = threading.RLock()
_DEFAULT_RERANKER: BGERReranker | None = None


def resolve_reranker_model(model_name: str | None = None) -> str:
    if model_name and Path(model_name).is_dir():
        return str(Path(model_name).resolve())

    env_path = os.getenv("RERANKER_MODEL_PATH", "").strip()
    if env_path and Path(env_path).is_dir():
        return str(Path(env_path).resolve())

    env_model = os.getenv("RERANKER_MODEL_ID", "").strip()
    if env_model:
        return env_model

    return model_name or BGE_RERANKER_MODEL_ID


class BGERReranker:
    def __init__(
        self,
        model_name: str | None = None,
        *,
        batch_size: int = 16,
        max_length: int = 512,
        device: str | None = None,
        log: bool = True,
    ) -> None:
        self.model_name = resolve_reranker_model(model_name)
        self.batch_size = max(1, int(batch_size))
        self.max_length = max(1, int(max_length))
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._log_enabled = log
        self._model: AutoModelForSequenceClassification | None = None
        self._tokenizer: AutoTokenizer | None = None
        self._load_lock = threading.RLock()
        self._inference_lock = threading.Lock()

    @property
    def model(self) -> AutoModelForSequenceClassification:
        self._ensure_loaded()
        assert self._model is not None
        return self._model

    @property
    def tokenizer(self) -> AutoTokenizer:
        self._ensure_loaded()
        assert self._tokenizer is not None
        return self._tokenizer

    def _log(self, message: str) -> None:
        if self._log_enabled:
            print(message, file=sys.stderr, flush=True)

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return

        with self._load_lock:
            if self._model is not None and self._tokenizer is not None:
                return

            self._log(f"[fhs][rerank] Loading reranker: {self.model_name}")
            tokenizer = AutoTokenizer.from_pretrained(self.model_name)

            model_kwargs: dict[str, Any] = {}
            if self.device == "cuda":
                model_kwargs["torch_dtype"] = torch.float16

            model = AutoModelForSequenceClassification.from_pretrained(self.model_name, **model_kwargs)
            model.eval()
            model.to(self.device)
            if self.device == "cuda":
                model = model.half()

            self._tokenizer = tokenizer
            self._model = model
            self._log(f"[fhs][rerank] Ready on {self.device}")

    def score_pairs(
        self,
        query: str,
        documents: list[str],
        *,
        batch_size: int | None = None,
    ) -> list[float]:
        if not documents:
            return []

        self._ensure_loaded()
        tokenizer = self.tokenizer
        model = self.model
        effective_batch_size = max(1, int(batch_size or self.batch_size))
        scores: list[float] = []

        with self._inference_lock:
            with torch.inference_mode():
                for start in range(0, len(documents), effective_batch_size):
                    batch_docs = documents[start : start + effective_batch_size]
                    encoded = tokenizer(
                        [query] * len(batch_docs),
                        batch_docs,
                        padding=True,
                        truncation=True,
                        max_length=self.max_length,
                        return_tensors="pt",
                    )
                    encoded = {key: value.to(self.device) for key, value in encoded.items()}
                    outputs = model(**encoded)
                    logits = outputs.logits
                    if logits.ndim == 1:
                        batch_scores = logits
                    elif logits.shape[-1] == 1:
                        batch_scores = logits.squeeze(-1)
                    else:
                        batch_scores = logits[:, -1]
                    scores.extend(batch_scores.float().detach().cpu().tolist())

        return [float(score) for score in scores]


def get_default_reranker() -> BGERReranker:
    global _DEFAULT_RERANKER

    if _DEFAULT_RERANKER is not None:
        return _DEFAULT_RERANKER

    with _LOCK:
        if _DEFAULT_RERANKER is None:
            _DEFAULT_RERANKER = BGERReranker()
        return _DEFAULT_RERANKER


def build_rerank_document(meta: dict[str, Any], *, description_limit: int = 800) -> str:
    title = str(meta.get("title") or "").strip()
    author = str(meta.get("author") or "").strip()
    category = str(meta.get("category_norm") or meta.get("category") or "").strip()
    description = str(meta.get("description") or meta.get("embedding_text") or "").strip()
    description = " ".join(description.split())
    if description_limit > 0 and len(description) > description_limit:
        description = description[:description_limit].rstrip()

    parts: list[str] = []
    if title:
        parts.append(f"Title: {title}")
    if author:
        parts.append(f"Author: {author}")
    if category:
        parts.append(f"Category: {category}")
    if description:
        parts.append(f"Description: {description}")

    if parts:
        return "\n".join(parts)

    fallback = str(meta.get("page_content") or meta.get("doc_id") or meta.get("product_code") or "").strip()
    return " ".join(fallback.split())