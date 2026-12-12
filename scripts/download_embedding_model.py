"""
Optional: copy embedding model into project (~1GB) for offline deploy only.

Default workflow uses HuggingFace cache (~/.cache/huggingface) — you do NOT need this script.

Usage (from fhs_book_recommender):
    ..\\.venv\\Scripts\\python.exe scripts\\download_embedding_model.py
Then set USE_LOCAL_EMBEDDING_MODEL=1 in .env
"""
from __future__ import annotations

from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "data" / "artifacts" / "models" / "paraphrase-multilingual-mpnet-base-v2"
REPO = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"


def main() -> None:
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {REPO} -> {TARGET}")
    path = snapshot_download(
        repo_id=REPO,
        local_dir=str(TARGET),
        local_dir_use_symlinks=False,
    )
    print("Done:", path)
    print("Set EMBEDDING_MODEL_PATH optional; app auto-detects this folder.")


if __name__ == "__main__":
    main()
