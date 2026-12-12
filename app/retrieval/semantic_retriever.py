from __future__ import annotations

from pathlib import Path
from typing import Any
import re

from app.retrieval.resource_cache import get_chroma_db



def _parse_doc_id(text: str) -> str:
    first = text.strip().split()[0].strip('"').replace('"', "")
    if first.isdigit():
        return first

    match = re.search(r"\b\d{10,14}\b", text)
    if match:
        return match.group(0)

    return first


def search_semantic(
    query: str,
    persist_dir: Path,
    model_name: str,
    top_k: int = 10,
) -> list[dict[str, Any]]:
    # Model + Chroma client cached in-process (load once per server / notebook kernel).
    db = get_chroma_db(persist_dir, model_name)
    results = db.similarity_search_with_score(query, k=top_k)
    outputs: list[dict[str, Any]] = []
    for doc, score in results:
        product_code = _parse_doc_id(doc.page_content)
        outputs.append(
            {
                "product_code": product_code,
                "score": score,
                "preview": " ".join(doc.page_content.split()[1:])[:200],
                "page_content": doc.page_content,
                "metadata": doc.metadata,
            }
        )
    return outputs
