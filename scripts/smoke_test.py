"""Quick smoke test: warmup, semantic search, post-filter, lowercase author."""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.filters.post_filter import filter_search_hits
from app.filters.search_filters import build_search_filters
from app.mcp_server.server import _run_semantic_pipeline
from app.retrieval.resource_cache import warmup_retrieval

CHROMA = ROOT / "data" / "artifacts" / "chroma_db_new2"


def main() -> None:
    print("1) Warmup...")
    t0 = time.time()
    warmup_retrieval(CHROMA, log=True)
    print(f"   warmup {time.time() - t0:.1f}s")

    query = "sach ve chien tranh"
    print(f"2) Semantic: {query!r}")
    t1 = time.time()
    hits = _run_semantic_pipeline(query, top_k=10)
    print(f"   {len(hits)} hits in {time.time() - t1:.1f}s")

    print("3) Filter author 'hugo' (lowercase)...")
    f = build_search_filters(author="hugo")
    filtered = filter_search_hits(hits, f)
    print(f"   {len(filtered)} after filter")
    for h in filtered[:3]:
        m = h["metadata"]
        print("  -", m.get("title"), "|", m.get("author"))

    print("OK")


if __name__ == "__main__":
    main()
