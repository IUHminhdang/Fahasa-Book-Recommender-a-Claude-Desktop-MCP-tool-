from __future__ import annotations

from pathlib import Path
import csv
import json
import re
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from rank_bm25 import BM25Okapi

from app.indexing.bm25_index import load_bm25, load_processed_df, simple_tokenize
from app.ranking.semantic_then_bm25 import _extract_candidate_id, _find_match_row
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
DATA_DIR = ROOT_DIR / "data"
ARTIFACTS_DIR = DATA_DIR / "artifacts"

DEFAULT_NOTEBOOK = ROOT_DIR / "phase_7_evaluate.ipynb"
DEFAULT_OUTPUT = DATA_DIR / "eval" / "eval_candidates.csv"
DEFAULT_CHROMA_DIR = ARTIFACTS_DIR / "chroma_db_new2"
DEFAULT_BM25_PATH = ARTIFACTS_DIR / "bm25.pkl"
DEFAULT_PROCESSED_CSV = DATA_DIR / "processed" / "books_processed.csv"
DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"


def load_descriptions_from_notebook(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    payload = json.loads(text)

    # Try robust extraction: look for a code cell that defines `descriptions` and
    # contains a triple-quoted block. Handles different source chunking styles.
    for cell in payload.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        src_lines = cell.get("source", [])
        if not src_lines:
            continue

        # join and attempt regex first
        source = "\n".join(src_lines)
        match = re.search(r"descriptions\s*=\s*([ruRU]{0,2})\"\"\"(.*?)\"\"\"", source, flags=re.S)
        if match:
            block = match.group(2)
            lines = [line.strip() for line in block.splitlines() if line.strip()]
            if lines:
                return lines

        # fallback: find the line where descriptions starts and then collect following lines
        for idx, line in enumerate(src_lines):
            if "descriptions" in line and '"""' in line:
                # if opening quotes and content on same line
                rest = line.split('"""', 1)[1]
                collected = []
                if rest.strip():
                    collected.append(rest)
                # collect subsequent lines until closing triple quotes
                for sub in src_lines[idx + 1 :]:
                    if '"""' in sub:
                        part = sub.split('"""', 1)[0]
                        if part.strip():
                            collected.append(part)
                        break
                    collected.append(sub)
                lines = [l.strip() for l in collected if l.strip()]
                if lines:
                    return lines

    return []


def _semantic_hits(query: str, db: Chroma, top_k: int) -> list[dict[str, object]]:
    results = db.similarity_search_with_score(query, k=top_k)
    outputs: list[dict[str, object]] = []
    for doc, score in results:
        outputs.append(
            {
                "score": score,
                "page_content": doc.page_content,
                "metadata": doc.metadata,
            }
        )
    return outputs


def _semantic_only(
    query: str,
    db: Chroma,
    df_all,
    top_k: int,
    id_field: str,
) -> list[dict[str, object]]:
    sem_hits = _semantic_hits(query, db, top_k)
    outputs: list[dict[str, object]] = []
    for hit in sem_hits:
        doc_id = _extract_candidate_id(hit, id_field)
        if not doc_id:
            continue
        row = _find_match_row(df_all, doc_id, id_field)
        if row.empty:
            continue
        meta = row.iloc[0]
        outputs.append(
            {
                "doc_id": str(meta.get("product_code", doc_id)),
                "score": float(hit.get("score", 0.0)),
                "metadata": meta.to_dict(),
            }
        )
        if len(outputs) >= top_k:
            break
    return outputs


def _semantic_then_bm25(
    query: str,
    db: Chroma,
    df_all,
    candidate_k: int,
    final_k: int,
    id_field: str,
) -> list[dict[str, object]]:
    sem_hits = _semantic_hits(query, db, candidate_k)

    candidates: list[dict[str, object]] = []
    texts: list[list[str]] = []
    doc_ids: list[str] = []

    for hit in sem_hits:
        doc_id = _extract_candidate_id(hit, id_field)
        if not doc_id:
            continue
        row = _find_match_row(df_all, doc_id, id_field)
        if row.empty:
            continue
        text = str(row.iloc[0].get("bm25_text", ""))
        tokenized = simple_tokenize(text)
        if not tokenized:
            continue
        candidates.append({"doc_id": doc_id, "metadata": row.iloc[0].to_dict()})
        texts.append(tokenized)
        doc_ids.append(doc_id)

    if not texts:
        return []

    bm25 = BM25Okapi(texts)
    q_tokens = simple_tokenize(query)
    scores = bm25.get_scores(q_tokens)

    ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:final_k]
    outputs: list[dict[str, object]] = []
    for idx, score in ranked:
        outputs.append(
            {
                "doc_id": doc_ids[idx],
                "score": float(score),
                "metadata": candidates[idx]["metadata"],
            }
        )
    return outputs


def _bm25_only(
    query: str,
    bm25_index,
    df_all,
    top_k: int,
) -> list[dict[str, object]]:
    tokens = simple_tokenize(query)
    scores = bm25_index.bm25.get_scores(tokens)
    ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:top_k]

    outputs: list[dict[str, object]] = []
    for idx, score in ranked:
        doc_id = str(bm25_index.doc_ids[idx])
        row = df_all[df_all["doc_id"].astype(str) == doc_id]
        if row.empty:
            row = _find_match_row(df_all, doc_id, "doc_id")
        if row.empty:
            continue
        meta = row.iloc[0]
        outputs.append(
            {
                "doc_id": doc_id,
                "score": float(score),
                "metadata": meta.to_dict(),
            }
        )
    return outputs


def _get_meta_value(meta: dict, key: str) -> str:
    value = meta.get(key, "")
    if value is None:
        return ""
    return str(value)


def _write_rows(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Define canonical fieldnames so we can write header even when rows is empty
    fieldnames = [
        "description_id",
        "description",
        "mode",
        "rank",
        "doc_id",
        "product_code",
        "title",
        "author",
        "category",
        "rating",
        "price",
        "publisher",
        "publish_year",
        "book_format",
        "translator",
        "language",
        "num_pages",
        "score",
    ]
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        if rows:
            writer.writerows(rows)


def main() -> None:
    descriptions = load_descriptions_from_notebook(DEFAULT_NOTEBOOK)
    if not descriptions:
        print(f"No descriptions found in {DEFAULT_NOTEBOOK}")
        descriptions = []
    descriptions = descriptions[:50]

    print(f"Loaded {len(descriptions)} descriptions", flush=True)

    print("Paths:")
    print(" - processed csv:", DEFAULT_PROCESSED_CSV.exists(), DEFAULT_PROCESSED_CSV)
    print(" - chroma dir:", DEFAULT_CHROMA_DIR.exists(), DEFAULT_CHROMA_DIR)
    print(" - bm25 path:", DEFAULT_BM25_PATH.exists(), DEFAULT_BM25_PATH)

    df_all = load_processed_df(DEFAULT_PROCESSED_CSV)
    embedding = HuggingFaceEmbeddings(
        model_name=DEFAULT_MODEL,
        model_kwargs={"device": "cpu"},
    )
    db = Chroma(
        persist_directory=str(DEFAULT_CHROMA_DIR),
        embedding_function=embedding,
    )
    bm25_index = load_bm25(DEFAULT_BM25_PATH)

    rows: list[dict[str, str]] = []
    for desc_idx, query in enumerate(descriptions, start=1):
        if desc_idx == 1 or desc_idx % 5 == 0:
            print(
                f"Processing description {desc_idx}/{len(descriptions)}",
                flush=True,
            )
        semantic_hits = _semantic_only(
            query=query,
            db=db,
            df_all=df_all,
            top_k=5,
            id_field="product_code",
        )
        hybrid_hits = _semantic_then_bm25(
            query=query,
            db=db,
            df_all=df_all,
            candidate_k=20,
            final_k=5,
            id_field="product_code",
        )
        bm25_hits = _bm25_only(
            query=query,
            bm25_index=bm25_index,
            df_all=df_all,
            top_k=5,
        )

        for mode, hits in (
            ("semantic", semantic_hits),
            ("semantic_rerank", hybrid_hits),
            ("bm25", bm25_hits),
        ):
            for rank, hit in enumerate(hits, start=1):
                meta = hit.get("metadata", {})
                rows.append(
                    {
                        "description_id": str(desc_idx),
                        "description": query,
                        "mode": mode,
                        "rank": str(rank),
                        "doc_id": str(hit.get("doc_id", "")),
                        "product_code": _get_meta_value(meta, "product_code"),
                        "title": _get_meta_value(meta, "title"),
                        "author": _get_meta_value(meta, "author"),
                        "category": _get_meta_value(meta, "category_norm")
                        or _get_meta_value(meta, "category"),
                        "rating": _get_meta_value(meta, "rating"),
                        "price": _get_meta_value(meta, "price"),
                        "publisher": _get_meta_value(meta, "publisher"),
                        "publish_year": _get_meta_value(meta, "publish_year"),
                        "book_format": _get_meta_value(meta, "book_format"),
                        "translator": _get_meta_value(meta, "translator"),
                        "language": _get_meta_value(meta, "language_norm"),
                        "num_pages": _get_meta_value(meta, "num_pages"),
                        "score": str(hit.get("score", "")),
                    }
                )

    _write_rows(DEFAULT_OUTPUT, rows)
    print(f"Wrote {len(rows)} rows to {DEFAULT_OUTPUT}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback

        print("ERROR during CSV generation:", e)
        traceback.print_exc()
        raise
