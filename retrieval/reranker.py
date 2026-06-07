"""
reranker.py — cross-encoder reranker using ms-marco-MiniLM-L-6-v2.
Scores (query, chunk) pairs jointly and returns top-5.
"""

from __future__ import annotations

from typing import List

from sentence_transformers import CrossEncoder

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
TOP_K_RERANK = 5

_model: CrossEncoder | None = None


def _get_model() -> CrossEncoder:
    global _model
    if _model is None:
        _model = CrossEncoder(RERANKER_MODEL, max_length=512)
    return _model


def rerank(query: str, chunks: List[dict], top_k: int = TOP_K_RERANK) -> List[dict]:
    """
    Score each (query, chunk) pair with the cross-encoder and return top_k.
    Adds a "rerank_score" field to each chunk dict.
    """
    if not chunks:
        return []

    model = _get_model()
    pairs = [(query, c["text"]) for c in chunks]
    scores = model.predict(pairs)

    for chunk, score in zip(chunks, scores):
        chunk["rerank_score"] = float(score)

    ranked = sorted(chunks, key=lambda c: c["rerank_score"], reverse=True)
    return ranked[:top_k]
