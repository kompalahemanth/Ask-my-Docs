"""
bm25_retriever.py — lexical keyword search using rank_bm25.
"""

from __future__ import annotations

from typing import List

from ingestion.bm25_builder import load_index


def bm25_search(query: str, top_k: int = 20) -> List[dict]:
    """
    Search the BM25 index.

    Returns list of:
        {"id": str, "text": str, "source": str, "chunk_index": int, "score": float}
    """
    try:
        index, chunks = load_index()
    except FileNotFoundError:
        return []

    tokenized_query = query.lower().split()
    scores = index.get_scores(tokenized_query)

    ranked = sorted(
        enumerate(scores), key=lambda x: x[1], reverse=True
    )[:top_k]

    results = []
    for idx, score in ranked:
        if score <= 0:
            continue
        c = chunks[idx]
        results.append(
            {
                "id": c.get("id", str(idx)),
                "text": c["text"],
                "source": c.get("source", ""),
                "chunk_index": c.get("chunk_index", idx),
                "score": float(score),
            }
        )
    return results
