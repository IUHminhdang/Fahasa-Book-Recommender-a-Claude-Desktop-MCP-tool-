import os
from pathlib import Path
import traceback

# environment guards
os.environ["USE_TF"] = "0"
os.environ["TRANSFORMERS_NO_TF_IMPORT"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

try:
    print('PYTHON:', Path(sys.executable) if 'sys' in globals() else 'unknown')
except Exception:
    pass

try:
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_chroma import Chroma
    import pandas as pd
    print('Imports OK')

    MODEL_NAME = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
    PERSIST_DIR = Path("data/artifacts/chroma_db_new2")

    embedding = HuggingFaceEmbeddings(
        model_name=MODEL_NAME,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"batch_size": 16, "normalize_embeddings": True},
    )
    print('Embedding created')

    chroma_db = Chroma(persist_directory=str(PERSIST_DIR), embedding_function=embedding)
    print('Chroma loaded')

    query = "truyen tranh phieu luu"
    results = chroma_db.similarity_search_with_score(query, k=3)
    for doc, score in results:
        print('SCORE', score, 'PREVIEW', doc.page_content[:200])

except Exception as e:
    print('ERROR:')
    traceback.print_exc()
