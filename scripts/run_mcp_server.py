"""
MCP server entrypoint for Claude Desktop (stdio).

IMPORTANT: Do not load the embedding model here — Claude needs an immediate
stdio handshake. Model loads lazily on the first semantic_search call.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# Quieter / faster HuggingFace startup
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path(__file__).resolve().parents[1]
root_str = str(ROOT)
if root_str not in sys.path:
    sys.path.insert(0, root_str)

from app.mcp_server.server import main

if __name__ == "__main__":
    print("[fhs] MCP server starting (model loads on first search)...", file=sys.stderr, flush=True)
    main()
