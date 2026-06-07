"""
ingest.py — orchestrates: chunk → embed → store in ChromaDB + BM25 index.
Run: python ingestion/ingest.py --path ./your-docs/
"""

from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path
from typing import List

from ingestion.chunker import chunk_file
from ingestion.embedder import embed_texts
from ingestion.bm25_builder import build_and_save, load_index, save_index, build_index, BM25_INDEX_PATH
from retrieval.vector_store import get_collection

SUPPORTED = {".pdf", ".md", ".txt", ".text"}


def ingest_file(file_path: str | Path) -> List[dict]:
    """Chunk, embed, and index a single file. Returns the list of chunks."""
    path = Path(file_path)
    print(f"[ingest] Processing: {path.name}")

    chunks = chunk_file(path)
    print(f"[ingest]   → {len(chunks)} chunks")

    texts = [c["text"] for c in chunks]
    embeddings = embed_texts(texts)
    print(f"[ingest]   → embeddings done ({len(embeddings[0])}d)")

    # Build IDs and metadata for ChromaDB
    ids = [str(uuid.uuid4()) for _ in chunks]
    for c, cid in zip(chunks, ids):
        c["id"] = cid

    collection = get_collection()
    collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=texts,
        metadatas=[{"source": c["source"], "chunk_index": c["chunk_index"]} for c in chunks],
    )
    print(f"[ingest]   → stored in ChromaDB")
    return chunks


def ingest_directory(dir_path: str | Path) -> None:
    """Ingest all supported files in a directory."""
    directory = Path(dir_path)
    files = [f for f in directory.rglob("*") if f.suffix.lower() in SUPPORTED]

    if not files:
        print(f"[ingest] No supported files found in {directory}")
        return

    all_chunks: List[dict] = []
    for f in files:
        try:
            chunks = ingest_file(f)
            all_chunks.extend(chunks)
        except Exception as e:
            print(f"[ingest] ERROR processing {f.name}: {e}")

    # Merge with existing BM25 index if present
    if BM25_INDEX_PATH.exists():
        existing_index, existing_chunks = load_index()
        all_chunks = existing_chunks + all_chunks

    build_and_save(all_chunks)
    print(f"[ingest] BM25 index built with {len(all_chunks)} total chunks")
    print(f"[ingest] Done. {len(files)} file(s) ingested.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest documents into Ask My Docs")
    parser.add_argument("--path", required=True, help="File or directory path to ingest")
    args = parser.parse_args()

    target = Path(args.path)
    if target.is_dir():
        ingest_directory(target)
    elif target.is_file():
        chunks = ingest_file(target)
        # Update BM25
        if BM25_INDEX_PATH.exists():
            _, existing = load_index()
            all_chunks = existing + chunks
        else:
            all_chunks = chunks
        build_and_save(all_chunks)
        print(f"[ingest] BM25 updated. Total chunks: {len(all_chunks)}")
    else:
        print(f"[ingest] Path not found: {target}")
