from __future__ import annotations

from pathlib import Path

from app.ranking.hybrid_ranker import HybridConfig, HybridWeights, hybrid_search


def main() -> None:
    config = HybridConfig(
        bm25_path=Path("data/artifacts/bm25.pkl"),
        chroma_dir=Path("data/artifacts/chroma_db"),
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
        print(
            item["score"],
            "|",
            meta.get("title"),
            "|",
            meta.get("author"),
            "|",
            meta.get("category_norm"),
        )


if __name__ == "__main__":
    main()
