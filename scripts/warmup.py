"""Preload embedding model + Chroma. Run before Gradio/MCP if the first query hangs."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.retrieval.resource_cache import ensure_retrieval_ready

CHROMA = ROOT / "data" / "artifacts" / "chroma_db_new2"

if __name__ == "__main__":
    info = ensure_retrieval_ready(CHROMA, log=True)
    print("OK:", info)
