"""
vector_store.py — ChromaDB client wrapper.
Provides a persistent local vector collection.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List

import chromadb
from chromadb.config import Settings

CHROMA_DIR = Path(os.getenv("CHROMA_DIR", "data/chroma"))
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION", "ask_my_docs")

_client: chromadb.PersistentClient | None = None


def _get_client() -> chromadb.PersistentClient:
    global _client
    if _client is None:
        CHROMA_DIR.mkdir(parents=True, exist_ok=True)
        _client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return _client


def get_collection():
    """Get or create the ChromaDB collection."""
    client = _get_client()
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def vector_search(query_embedding: List[float], top_k: int = 20) -> List[dict]:
    """
    Run a vector similarity search.

    Returns list of:
        {"id": str, "text": str, "source": str, "chunk_index": int, "score": float}
    """
    collection = get_collection()
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, collection.count() or 1),
        include=["documents", "metadatas", "distances"],
    )

    hits = []
    if not results["ids"] or not results["ids"][0]:
        return hits

    for i, doc_id in enumerate(results["ids"][0]):
        doc = results["documents"][0][i]
        meta = results["metadatas"][0][i]
        dist = results["distances"][0][i]
        hits.append(
            {
                "id": doc_id,
                "text": doc,
                "source": meta.get("source", ""),
                "chunk_index": meta.get("chunk_index", 0),
                "score": 1.0 - dist,  # cosine similarity
            }
        )
    return hits


def delete_collection() -> None:
    """Drop and recreate the collection (use with caution)."""
    client = _get_client()
    client.delete_collection(COLLECTION_NAME)
