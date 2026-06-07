"""
hybrid.py — Reciprocal Rank Fusion (RRF) merges BM25 and vector search results.

RRF formula: score(d) = Σ 1 / (k + rank(d))
where k=60 is the standard constant that dampens the impact of high ranks.
"""

from __future__ import annotations

from typing import List

RRF_K = 60


def reciprocal_rank_fusion(
    *result_lists: List[dict], top_k: int = 20
) -> List[dict]:
    """
    Merge multiple ranked result lists using Reciprocal Rank Fusion.

    Each list must contain dicts with at least {"id": str, "text": str}.
    Returns a merged, deduplicated list sorted by RRF score (descending).
    """
    rrf_scores: dict[str, float] = {}
    id_to_chunk: dict[str, dict] = {}

    for result_list in result_lists:
        for rank, chunk in enumerate(result_list):
            cid = chunk["id"]
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (RRF_K + rank + 1)
            id_to_chunk[cid] = chunk

    sorted_ids = sorted(rrf_scores, key=lambda cid: rrf_scores[cid], reverse=True)

    merged = []
    for cid in sorted_ids[:top_k]:
        chunk = id_to_chunk[cid].copy()
        chunk["rrf_score"] = rrf_scores[cid]
        merged.append(chunk)

    return merged
