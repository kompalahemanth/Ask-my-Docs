"""
bm25_builder.py — builds a rank_bm25 index from a list of chunk dicts and persists it.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import List

from rank_bm25 import BM25Okapi

BM25_INDEX_PATH = Path("data/bm25_index.pkl")


def _tokenize(text: str) -> List[str]:
    return text.lower().split()


def build_index(chunks: List[dict]) -> BM25Okapi:
    """Build a BM25 index from a list of chunk dicts that each have a 'text' key."""
    corpus = [_tokenize(c["text"]) for c in chunks]
    return BM25Okapi(corpus)


def save_index(index: BM25Okapi, chunks: List[dict], path: Path = BM25_INDEX_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump({"index": index, "chunks": chunks}, f)


def load_index(path: Path = BM25_INDEX_PATH) -> tuple[BM25Okapi, List[dict]]:
    with open(path, "rb") as f:
        obj = pickle.load(f)
    return obj["index"], obj["chunks"]


def build_and_save(chunks: List[dict], path: Path = BM25_INDEX_PATH) -> BM25Okapi:
    index = build_index(chunks)
    save_index(index, chunks, path)
    return index
