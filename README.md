# FHS Book Recommender (Vietnamese)

## Deploy

- Embedding: HuggingFace cache `~/.cache/huggingface` → load **once per process** into RAM
- Chroma/BM25 artifacts: `data/artifacts/`
- Guide: [docs/DEPLOY.md](docs/DEPLOY.md)

## Phase 3: Semantic Retrieval

### 1) Build vector index
- Run Phase 2 notebook to produce processed data.
- Use Phase 3 notebook to build embeddings and persist Chroma DB.

### 2) Query examples (Python)
```python
from pathlib import Path
from app.retrieval.semantic_retriever import search_semantic

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
PERSIST_DIR = Path("data/artifacts/chroma_db_new2")

results = search_semantic("truyen tranh phiêu lưu", PERSIST_DIR, MODEL_NAME, top_k=5)
for item in results:
    print(item["score"], item["metadata"].get("title"))
```

### 3) Dependencies
See requirements.txt

## Phase 4: BM25 Retrieval

### 1) Build BM25 index
- Run Phase 2 to produce data/processed/books_processed.csv
- Run Phase 4 notebook to build BM25 index

### 2) Query example (Python)
```python
from pathlib import Path
from app.retrieval.bm25_retriever import search_bm25

BM25_PATH = Path("data/artifacts/bm25.pkl")
results = search_bm25("truyen tranh phieu luu", BM25_PATH, top_k=5)
print(results)
```

## Phase 5: Hybrid Retrieval + Weighted Reranking

### 1) Query example (Python)
```python
from pathlib import Path
from app.ranking.hybrid_ranker import HybridConfig, HybridWeights, hybrid_search

config = HybridConfig(
    bm25_path=Path("data/artifacts/bm25.pkl"),
    chroma_dir=Path("data/artifacts/chroma_db_new2"),
    processed_csv=Path("data/processed/books_processed.csv"),
    model_name="sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
    top_k=5,
    bm25_k=40,
    semantic_k=40,
    weights=HybridWeights(semantic=0.55, bm25=0.35, rating=0.10),
)

filters = {
    "language_norm": "vi",
    "rating_min": 4.0,
}

results = hybrid_search("truyen tranh phieu luu", config, filters)
for item in results:
    meta = item["metadata"]
    print(item["score"], meta.get("title"), meta.get("author"))
```

### 2) Chroma -> BM25 rerank (recommended when score scales differ)
```python
from pathlib import Path
from app.ranking.semantic_then_bm25 import chroma_then_bm25
from app.ranking.hybrid_ranker import HybridConfig, HybridWeights

config = HybridConfig(
    bm25_path=Path("data/artifacts/bm25.pkl"),
    chroma_dir=Path("data/artifacts/chroma_db_new2"),
    processed_csv=Path("data/processed/books_processed.csv"),
    model_name="sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
    top_k=10,
    bm25_k=40,
    semantic_k=40,
    weights=HybridWeights(semantic=0.55, bm25=0.35, rating=0.10),
)

results = chroma_then_bm25(
    "truyen tranh phieu luu",
    config.chroma_dir,
    config.model_name,
    config.processed_csv,
    candidate_k=20,
    final_k=10,
)
for item in results:
    meta = item["metadata"]
    print(item["score"], meta.get("title"), meta.get("author"))
```

## MCP Server (Claude Desktop)

Expose book search as MCP tools for Claude Desktop.

```powershell
cd fhs_book_recommender
pip install -r requirements.txt
python -m app.mcp_server
```

Configure Claude: merge `claude_desktop_config.example.json` into `%APPDATA%\Claude\claude_desktop_config.json`, then restart Claude.

See [app/mcp_server/README.md](app/mcp_server/README.md) for tools and example prompts.
