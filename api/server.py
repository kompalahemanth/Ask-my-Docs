"""
server.py — FastAPI backend with SSE streaming endpoint.
Session ID passed via X-Session-ID header.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import AsyncGenerator

from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from graph.rag_graph import run_rag
from generation.generator import generate_answer_stream
from ingestion.ingest import ingest_file
from ingestion.bm25_builder import BM25_INDEX_PATH, load_index, build_and_save
from retrieval.vector_store import get_collection
from memory.session_store import clear_session, get_history

app = FastAPI(title="Ask My Docs API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = Path("data/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


# ── Models ────────────────────────────────────────────────────────────────────

class AskRequest(BaseModel):
    question: str


class AskResponse(BaseModel):
    answer: str
    citations: list
    rewritten_query: str
    turn_id: str


# ── Helpers ───────────────────────────────────────────────────────────────────

def _get_session_id(x_session_id: str | None) -> str:
    return x_session_id or str(uuid.uuid4())


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(
    body: AskRequest,
    x_session_id: str | None = Header(default=None),
):
    session_id = _get_session_id(x_session_id)
    result = run_rag(question=body.question, session_id=session_id)
    return AskResponse(
        answer=result["answer"],
        citations=result["citations"],
        rewritten_query=result["rewritten_query"],
        turn_id=result["turn_id"],
    )


@app.get("/ask/stream")
async def ask_stream(
    question: str,
    x_session_id: str | None = Header(default=None),
):
    """
    SSE streaming endpoint.
    Returns server-sent events:
        data: {"type": "token", "content": "..."}
        data: {"type": "citations", "data": [...]}
        data: {"type": "done"}
    """
    from graph.rag_graph import _get_graph, RAGState
    import asyncio

    session_id = _get_session_id(x_session_id)

    async def event_stream() -> AsyncGenerator[str, None]:
        # Run retrieval synchronously first (fast enough)
        from memory.query_rewriter import rewrite_query
        from retrieval.bm25_retriever import bm25_search
        from retrieval.vector_store import vector_search
        from retrieval.hybrid import reciprocal_rank_fusion
        from retrieval.reranker import rerank
        from generation.citation_mapper import map_citations
        from memory.session_store import save_turn
        from ingestion.embedder import embed_query
        import uuid as _uuid

        rewritten = rewrite_query(question, session_id)
        bm25_hits = bm25_search(rewritten, top_k=20)
        q_emb = embed_query(rewritten)
        vector_hits = vector_search(q_emb, top_k=20)
        merged = reciprocal_rank_fusion(bm25_hits, vector_hits, top_k=20)
        chunks = rerank(rewritten, merged, top_k=5)

        # Stream answer tokens
        full_answer = ""
        for token in generate_answer_stream(rewritten, chunks):
            full_answer += token
            yield f"data: {json.dumps({'type': 'token', 'content': token})}\n\n"

        # After streaming, map citations and save
        citations = map_citations(full_answer, chunks)
        yield f"data: {json.dumps({'type': 'citations', 'data': citations})}\n\n"

        turn_id = str(_uuid.uuid4())
        save_turn(
            session_id,
            {
                "turn_id": turn_id,
                "question": question,
                "rewritten": rewritten,
                "answer": full_answer,
                "chunk_ids": [c.get("id", "") for c in chunks],
            },
        )
        yield f"data: {json.dumps({'type': 'done', 'turn_id': turn_id})}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """Accept PDF, MD, or TXT upload and ingest it."""
    allowed = {".pdf", ".md", ".txt", ".text"}
    suffix = Path(file.filename).suffix.lower()
    if suffix not in allowed:
        raise HTTPException(400, f"Unsupported file type: {suffix}")

    dest = UPLOAD_DIR / file.filename
    content = await file.read()
    dest.write_bytes(content)

    try:
        chunks = ingest_file(dest)
        # Update BM25 with new chunks
        if BM25_INDEX_PATH.exists():
            _, existing = load_index()
            all_chunks = existing + chunks
        else:
            all_chunks = chunks
        build_and_save(all_chunks)

        return {
            "filename": file.filename,
            "chunks": len(chunks),
            "status": "ingested",
        }
    except Exception as e:
        raise HTTPException(500, f"Ingestion failed: {str(e)}")


@app.get("/documents")
def list_documents():
    """List all uploaded documents with chunk counts."""
    collection = get_collection()
    results = collection.get(include=["metadatas"])
    if not results["metadatas"]:
        return {"documents": []}

    counts: dict[str, int] = {}
    for meta in results["metadatas"]:
        src = meta.get("source", "unknown")
        counts[src] = counts.get(src, 0) + 1

    return {
        "documents": [
            {"name": name, "chunks": count}
            for name, count in sorted(counts.items())
        ]
    }


@app.get("/history")
def history(x_session_id: str | None = Header(default=None)):
    session_id = _get_session_id(x_session_id)
    turns = get_history(session_id, last_n=50)
    return {"session_id": session_id, "turns": turns}


@app.delete("/session")
def delete_session(x_session_id: str | None = Header(default=None)):
    session_id = _get_session_id(x_session_id)
    clear_session(session_id)
    return {"status": "cleared", "session_id": session_id}
