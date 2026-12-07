"""Create or reopen a ChromaDB collection for one document."""
from functools import lru_cache

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from src.config import EMBEDDING_MODEL, CHROMA_DIR


@lru_cache(maxsize=1)
def get_embeddings():
    # Runs locally and is free. The model downloads on first use.
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )


def build_vectorstore(chunks, collection_name: str):
    """One collection per document, so documents never mix.
    If the collection already exists (same file uploaded again), reuse it."""
    store = Chroma(
        collection_name=collection_name,
        embedding_function=get_embeddings(),
        persist_directory=CHROMA_DIR,
        collection_metadata={"hnsw:space": "cosine"},  # distance = 1 - cosine similarity
    )
    if store._collection.count() == 0:
        store.add_documents(chunks)
    return store
