from __future__ import annotations

from pathlib import Path

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_chroma import Chroma

from app.retrieval.resource_cache import get_embedding_function


DEFAULT_COLLECTION = "langchain"


def load_tagged_documents(tagged_path: Path):
    raw_docs = TextLoader(str(tagged_path), encoding="utf-8").load()
    splitter = CharacterTextSplitter(separator="\n", chunk_size=1, chunk_overlap=0)
    return splitter.split_documents(raw_docs)


def build_chroma_index_from_tagged(
    tagged_path: Path,
    persist_dir: Path,
    model_name: str,
    collection_name: str = DEFAULT_COLLECTION,
) -> Chroma:
    documents = load_tagged_documents(tagged_path)
    embedding = get_embedding_function(model_name)
    persist_dir.mkdir(parents=True, exist_ok=True)
    db = Chroma.from_documents(
        documents,
        embedding=embedding,
        persist_directory=str(persist_dir),
        collection_name=collection_name,
    )
    db.persist()
    return db


def load_chroma(
    persist_dir: Path,
    model_name: str,
    collection_name: str = DEFAULT_COLLECTION,
) -> Chroma:
    from app.retrieval.resource_cache import get_chroma_db

    return get_chroma_db(persist_dir, model_name, collection_name)
