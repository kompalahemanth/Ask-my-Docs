"""
citation_mapper.py — maps each sentence in the LLM answer to its nearest
retrieved chunk using sentence-level cosine similarity.
This is done silently; the UI uses the mapping for hover-based citations.
"""

from __future__ import annotations

import re
from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer

from ingestion.embedder import MODEL_NAME

_model: SentenceTransformer | None = None


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def _split_sentences(text: str) -> List[str]:
    """Split answer text into individual sentences."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s.strip() for s in sentences if s.strip()]


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def map_citations(answer: str, chunks: List[dict]) -> List[dict]:
    """
    For each sentence in `answer`, find the most similar chunk.

    Returns a list of:
        {
            "sentence": str,
            "chunk_id": str,
            "chunk_text": str,
            "source": str,
            "similarity": float,
        }
    """
    if not chunks:
        sentences = _split_sentences(answer)
        return [{"sentence": s, "chunk_id": None, "chunk_text": "", "source": "", "similarity": 0.0} for s in sentences]

    model = _get_model()
    sentences = _split_sentences(answer)
    chunk_texts = [c["text"] for c in chunks]

    # Embed everything in one batch
    all_texts = sentences + chunk_texts
    all_embeddings = model.encode(all_texts, normalize_embeddings=True)

    sentence_embeddings = all_embeddings[: len(sentences)]
    chunk_embeddings = all_embeddings[len(sentences) :]

    mappings = []
    for sent, sent_emb in zip(sentences, sentence_embeddings):
        sims = [_cosine_sim(sent_emb, chunk_emb) for chunk_emb in chunk_embeddings]
        best_idx = int(np.argmax(sims))
        best_chunk = chunks[best_idx]
        mappings.append(
            {
                "sentence": sent,
                "chunk_id": best_chunk.get("id", str(best_idx)),
                "chunk_text": best_chunk["text"],
                "source": best_chunk.get("source", ""),
                "similarity": round(sims[best_idx], 4),
            }
        )
    return mappings
