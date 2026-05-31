"""
embedder.py — wraps BAAI/bge-large-en-v1.5 for producing 1024-d normalized embeddings.
"""

from __future__ import annotations

from typing import List

from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-large-en-v1.5"
_model: SentenceTransformer | None = None


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def embed_texts(texts: List[str], batch_size: int = 32) -> List[List[float]]:
    """
    Embed a list of strings.
    Returns a list of 1024-dimensional float vectors (normalized).
    """
    model = _get_model()
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=len(texts) > 100,
    )
    return vectors.tolist()


def embed_query(query: str) -> List[float]:
    """Embed a single query string. BGE expects a prefix for queries."""
    prefixed = f"Represent this sentence for searching relevant passages: {query}"
    model = _get_model()
    vec = model.encode([prefixed], normalize_embeddings=True)
    return vec[0].tolist()
