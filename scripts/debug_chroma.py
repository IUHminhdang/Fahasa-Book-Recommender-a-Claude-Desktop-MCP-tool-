from pathlib import Path
import traceback

from app.retrieval.resource_cache import resolve_embedding_model, get_embedding_function, get_chroma_db
from app.retrieval.semantic_retriever import search_semantic
from app.indexing.bm25_index import load_processed_df

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CHROMA_DIR = DATA_DIR / "artifacts" / "chroma_db_new2"
MODEL = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
PROCESSED = DATA_DIR / "processed" / "books_processed.csv"

print("ROOT:", ROOT)
print("CHROMA_DIR:", CHROMA_DIR, "exists=", CHROMA_DIR.is_dir())
print("PROCESSED:", PROCESSED, "exists=", PROCESSED.is_file())

try:
    resolved = resolve_embedding_model(MODEL)
    print("Resolved embedding model:", resolved)
except Exception:
    print("Error resolving embedding model:")
    traceback.print_exc()

try:
    emb_fn = get_embedding_function(MODEL)
    print("Loaded embedding function:", type(emb_fn))
except Exception:
    print("Error loading embedding function:")
    traceback.print_exc()

try:
    db = get_chroma_db(CHROMA_DIR, MODEL)
    print("Loaded Chroma DB object:", type(db))
except Exception:
    print("Error loading Chroma DB:")
    traceback.print_exc()

try:
    print("Running semantic search sample...")
    hits = search_semantic("truyen tranh phieu luu", CHROMA_DIR, MODEL, top_k=5)
    print("Semantic hits count:", len(hits))
    for i, h in enumerate(hits, 1):
        print(i, h.get("product_code"), h.get("score"), str(h.get("metadata")[:1] if h.get("metadata") else h.get("preview")))
except Exception:
    print("Error during semantic search:")
    traceback.print_exc()

try:
    df = load_processed_df(PROCESSED)
    print("Processed CSV rows:", len(df))
    print("Columns:", df.columns.tolist())
    if "bm25_text" in df.columns:
        print("bm25_text sample:", str(df["bm25_text"].dropna().astype(str).head(1).iloc[0])[:200])
except Exception:
    print("Error loading processed CSV:")
    traceback.print_exc()
