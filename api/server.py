"""
server.py — FastAPI backend with SSE streaming.
Now returns verdict (VERIFIED / RETRIED / FALLBACK) and retry_count.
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
from ingestion.ingest import ingest_file
from ingestion.bm25_builder import BM25_INDEX_PATH, load_index, build_and_save
from retrieval.vector_store import get_collection
from memory.session_store import clear_session, get_history
from dotenv import load_dotenv
app = FastAPI(title="Ask My Docs API", version="2.0.0")
load_dotenv()  # Load environment variables from .env file  
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = Path("data/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


class AskRequest(BaseModel):
    question: str


class AskResponse(BaseModel):
    answer:          str
    citations:       list
    rewritten_query: str
    verdict:         str    # "pass" | "fallback"
    retry_count:     int
    turn_id:         str


def _get_session_id(x_session_id: str | None) -> str:
    return x_session_id or str(uuid.uuid4())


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
        verdict=result["verdict"],
        retry_count=result["retry_count"],
        turn_id=result["turn_id"],
    )


@app.get("/ask/stream")
async def ask_stream(
    question: str,
    x_session_id: str | None = Header(default=None),
):
    """
    SSE streaming endpoint.
    Events:
        {"type": "token",     "content": "..."}
        {"type": "citations", "data": [...]}
        {"type": "verdict",   "verdict": "pass"|"fallback", "retry_count": int}
        {"type": "done",      "turn_id": "..."}
    """
    session_id = _get_session_id(x_session_id)

    async def event_stream() -> AsyncGenerator[str, None]:
        import uuid as _uuid
        from memory.query_rewriter import rewrite_query
        from retrieval.bm25_retriever import bm25_search
        from retrieval.vector_store import vector_search
        from retrieval.hybrid import reciprocal_rank_fusion
        from retrieval.reranker import rerank
        from generation.generator import generate_answer, generate_answer_stream
        from generation.citation_mapper import map_citations
        from critic.critic_agent import evaluate as critic_evaluate
        from critic.reformulator import reformulate
        from memory.session_store import save_turn
        from ingestion.embedder import embed_query

        CHUNK_WINDOWS = [5, 10, 20]
        MAX_RETRIES = 2
        FALLBACK = "I don't have enough information in the provided documents to answer that question."

        rewritten = rewrite_query(question, session_id)
        retry_count = 0
        verdict = "fail"
        full_answer = ""
        chunks = []

        while retry_count <= MAX_RETRIES:
            window = CHUNK_WINDOWS[min(retry_count, len(CHUNK_WINDOWS) - 1)]
            bm25_hits = bm25_search(rewritten, top_k=window * 4)
            q_emb = embed_query(rewritten)
            vector_hits = vector_search(q_emb, top_k=window * 4)
            merged = reciprocal_rank_fusion(bm25_hits, vector_hits, top_k=window * 4)
            chunks = rerank(rewritten, merged, top_k=window)

            # Stream tokens only on first attempt to avoid confusing UI
            if retry_count == 0:
                full_answer = ""
                for token in generate_answer_stream(rewritten, chunks):
                    full_answer += token
                    yield f"data: {json.dumps({'type': 'token', 'content': token})}\n\n"
            else:
                full_answer = generate_answer(rewritten, chunks)

            result = critic_evaluate(question=rewritten, answer=full_answer, chunks=chunks)
            verdict = result["verdict"]

            if verdict == "pass":
                break

            if retry_count < MAX_RETRIES:
                rewritten = reformulate(
                    question=question,
                    previous_query=rewritten,
                    critic_feedback=result["reason"],
                )
                retry_count += 1
            else:
                full_answer = FALLBACK
                verdict = "fallback"
                break

        citations = map_citations(full_answer, chunks) if verdict != "fallback" else []

        yield f"data: {json.dumps({'type': 'citations', 'data': citations})}\n\n"
        yield f"data: {json.dumps({'type': 'verdict', 'verdict': verdict, 'retry_count': retry_count})}\n\n"

        turn_id = str(_uuid.uuid4())
        save_turn(session_id, {
            "turn_id":     turn_id,
            "question":    question,
            "rewritten":   rewritten,
            "answer":      full_answer,
            "chunk_ids":   [c.get("id", "") for c in chunks],
            "verdict":     verdict,
            "retry_count": retry_count,
        })

        yield f"data: {json.dumps({'type': 'done', 'turn_id': turn_id})}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    allowed = {".pdf", ".md", ".txt", ".text"}
    suffix = Path(file.filename).suffix.lower()

    if suffix not in allowed:
        raise HTTPException(400, f"Unsupported file type: {suffix}")

    try:
        # Save file
        dest = UPLOAD_DIR / file.filename
        content = await file.read()
        dest.write_bytes(content)

        # Ingest
        chunks = ingest_file(dest)

        # Safety check (CRITICAL)
        if not chunks:
            return {
                "filename": file.filename,
                "chunks": 0,
                "status": "warning",
                "message": "No text extracted (PDF may be scanned or empty)"
            }

        # BM25 update
        if BM25_INDEX_PATH.exists():
            _, existing = load_index()
            all_chunks = existing + chunks
        else:
            all_chunks = chunks

        build_and_save(all_chunks)

        return {
            "filename": file.filename,
            "chunks": len(chunks),
            "status": "success",
            "message": "Document ingested successfully"
        }

    except Exception as e:
        # IMPORTANT: never crash frontend fetch
        return {
            "filename": file.filename,
            "chunks": 0,
            "status": "error",
            "message": str(e)
        }

@app.get("/documents")
def list_documents():
    collection = get_collection()
    results = collection.get(include=["metadatas"])
    if not results["metadatas"]:
        return {"documents": []}
    counts: dict[str, int] = {}
    for meta in results["metadatas"]:
        src = meta.get("source", "unknown")
        counts[src] = counts.get(src, 0) + 1
    return {"documents": [{"name": n, "chunks": c} for n, c in sorted(counts.items())]}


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
