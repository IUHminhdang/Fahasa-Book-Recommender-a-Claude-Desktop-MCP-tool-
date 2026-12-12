from __future__ import annotations

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"

from app.retrieval.resource_cache import HF_MODEL_ID, resolve_embedding_model

DEFAULT_MODEL = resolve_embedding_model(HF_MODEL_ID)
DEFAULT_RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
DEFAULT_CHROMA_DIR = DATA_DIR / "artifacts" / "chroma_db_new2"
DEFAULT_PROCESSED_CSV = DATA_DIR / "processed" / "books_processed.csv"

DEFAULT_CANDIDATE_POOL_SIZE = 50
DEFAULT_FINAL_TOP_K = 10
DEFAULT_RERANK_BATCH_SIZE = 16

DESCRIPTION_PREVIEW_CHARS = 400
