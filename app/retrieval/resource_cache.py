from __future__ import annotations

import os
import sqlite3
import sys
import threading
import time
from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
LOCAL_MODEL_DIR = DATA_DIR / "artifacts" / "models" / "paraphrase-multilingual-mpnet-base-v2"
HF_MODEL_ID = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
DEFAULT_COLLECTION = "langchain"

_lock = threading.RLock()
_ready_lock = threading.Lock()
_embeddings: dict[str, HuggingFaceEmbeddings] = {}
_chroma_clients: dict[tuple[str, str, str], Chroma] = {}
_ready_key: tuple[str, str] | None = None


def resolve_embedding_model(model_name: str | None = None) -> str:
    if model_name and Path(model_name).is_dir():
        return str(Path(model_name).resolve())

    env_path = os.getenv("EMBEDDING_MODEL_PATH", "").strip()
    if env_path and Path(env_path).is_dir():
        return str(Path(env_path).resolve())

    use_local = os.getenv("USE_LOCAL_EMBEDDING_MODEL", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }
    if use_local and LOCAL_MODEL_DIR.is_dir() and (LOCAL_MODEL_DIR / "config.json").is_file():
        return str(LOCAL_MODEL_DIR)

    return model_name or HF_MODEL_ID


def get_embedding_function(model_name: str | None = None) -> HuggingFaceEmbeddings:
    resolved = resolve_embedding_model(model_name)
    with _lock:
        # if resolved not in _embeddings:
        #     _embeddings[resolved] = HuggingFaceEmbeddings(
        #         model_name=resolved,
        #         model_kwargs={"device": os.getenv("EMBEDDING_DEVICE", "cpu")},
        #     )
        if resolved not in _embeddings:
            print("LOADING EMBEDDING", file=sys.stderr, flush=True)

            _embeddings[resolved] = HuggingFaceEmbeddings(
                model_name=resolved,
                model_kwargs={"device": os.getenv("EMBEDDING_DEVICE", "cpu")},
            )

            print("EMBEDDING LOADED", file=sys.stderr, flush=True)
        return _embeddings[resolved]
        


def detect_chroma_collection(persist_dir: Path) -> str:
    override = os.getenv("CHROMA_COLLECTION", "").strip()
    if override:
        return override

    db_path = Path(persist_dir) / "chroma.sqlite3"
    if not db_path.is_file():
        return DEFAULT_COLLECTION

    try:
        con = sqlite3.connect(db_path)
        rows = con.execute(
            """
            SELECT c.name, COUNT(e.id) AS n
            FROM collections c
            LEFT JOIN segments s ON s.collection = c.id
            LEFT JOIN embeddings e ON e.segment_id = s.id
            GROUP BY c.name
            ORDER BY n DESC
            """
        ).fetchall()
        con.close()
        for name, count in rows:
            if count and int(count) > 0:
                return str(name)
    except Exception:
        pass
    return DEFAULT_COLLECTION


def get_chroma_db(
    persist_dir: Path,
    model_name: str | None = None,
    collection_name: str | None = None,
) -> Chroma:
    if not collection_name:
        collection_name = detect_chroma_collection(persist_dir)

    resolved = resolve_embedding_model(model_name)
    persist_key = str(Path(persist_dir).resolve())
    cache_key = (persist_key, resolved, collection_name)

    with _lock:
        if cache_key not in _chroma_clients:
            _chroma_clients[cache_key] = Chroma(
                persist_directory=persist_key,
                embedding_function=get_embedding_function(resolved),
                collection_name=collection_name,
            )
        return _chroma_clients[cache_key]


def ensure_retrieval_ready(
    chroma_dir: Path,
    model_name: str | None = None,
    *,
    log: bool = True,
) -> dict[str, str]:
    """Load model + Chroma once per process (lazy, on first search)."""
    global _ready_key

    persist_key = str(Path(chroma_dir).resolve())
    resolved_model = resolve_embedding_model(model_name)
    key = (persist_key, resolved_model)

    if _ready_key == key:
        return {"model": resolved_model, "collection": detect_chroma_collection(chroma_dir)}

    with _ready_lock:
        if _ready_key == key:
            return {"model": resolved_model, "collection": detect_chroma_collection(chroma_dir)}

        def _log(msg: str) -> None:
            if log:
                print(msg, file=sys.stderr, flush=True)

        t0 = time.time()
        _log(f"[fhs] Loading embedding model: {resolved_model}")
        get_embedding_function(model_name)
        _log(f"[fhs] Model ready ({time.time() - t0:.1f}s)")

        collection = detect_chroma_collection(chroma_dir)
        _log(f"[fhs] Opening Chroma ({collection})...")
        t1 = time.time()
        get_chroma_db(chroma_dir, model_name, collection_name=collection)
        _log(f"[fhs] Chroma ready ({time.time() - t1:.1f}s)")

        _ready_key = key
        return {"model": resolved_model, "collection": collection}


def warmup_retrieval(
    chroma_dir: Path,
    model_name: str | None = None,
    *,
    log: bool = True,
    probe_search: bool = False,
) -> dict[str, str]:
    """Optional preload. probe_search=False avoids slow first query during startup."""
    info = ensure_retrieval_ready(chroma_dir, model_name, log=log)
    if probe_search:

        def _log(msg: str) -> None:
            if log:
                print(msg, file=sys.stderr, flush=True)

        t1 = time.time()
        db = get_chroma_db(chroma_dir, model_name, collection_name=info["collection"])
        db.similarity_search_with_score("warmup", k=1)
        _log(f"[fhs] Probe search done ({time.time() - t1:.1f}s)")
    return info


def clear_cache() -> None:
    global _ready_key
    with _lock:
        _embeddings.clear()
        _chroma_clients.clear()
    with _ready_lock:
        _ready_key = None
