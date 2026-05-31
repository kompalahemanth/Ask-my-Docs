"""
rag_graph.py — LangGraph StateGraph that orchestrates the full RAG pipeline.

Nodes (in order):
    rewrite  → rewrites query using conversation history
    retrieve → hybrid BM25 + vector search
    rerank   → cross-encoder reranking
    generate → LLM answer generation
    map      → citation mapping (sentence → chunk)
    save     → persist turn to session store
"""

from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional, TypedDict

from langgraph.graph import StateGraph, END

from memory.query_rewriter import rewrite_query
from memory.session_store import save_turn
from retrieval.bm25_retriever import bm25_search
from retrieval.vector_store import vector_search
from retrieval.hybrid import reciprocal_rank_fusion
from retrieval.reranker import rerank
from generation.generator import generate_answer
from generation.citation_mapper import map_citations
from ingestion.embedder import embed_query


# ── State ────────────────────────────────────────────────────────────────────

class RAGState(TypedDict):
    session_id: str
    question: str
    rewritten_query: str
    bm25_results: List[dict]
    vector_results: List[dict]
    merged_results: List[dict]
    reranked_chunks: List[dict]
    answer: str
    citations: List[dict]
    turn_id: str


# ── Nodes ────────────────────────────────────────────────────────────────────

def node_rewrite(state: RAGState) -> Dict[str, Any]:
    rewritten = rewrite_query(state["question"], state["session_id"])
    return {"rewritten_query": rewritten}


def node_retrieve(state: RAGState) -> Dict[str, Any]:
    q = state["rewritten_query"]

    # BM25 lexical search
    bm25_hits = bm25_search(q, top_k=20)

    # Vector semantic search
    q_emb = embed_query(q)
    vector_hits = vector_search(q_emb, top_k=20)

    # RRF merge
    merged = reciprocal_rank_fusion(bm25_hits, vector_hits, top_k=20)

    return {
        "bm25_results": bm25_hits,
        "vector_results": vector_hits,
        "merged_results": merged,
    }


def node_rerank(state: RAGState) -> Dict[str, Any]:
    top_chunks = rerank(state["rewritten_query"], state["merged_results"], top_k=5)
    return {"reranked_chunks": top_chunks}


def node_generate(state: RAGState) -> Dict[str, Any]:
    answer = generate_answer(state["rewritten_query"], state["reranked_chunks"])
    return {"answer": answer}


def node_map_citations(state: RAGState) -> Dict[str, Any]:
    citations = map_citations(state["answer"], state["reranked_chunks"])
    return {"citations": citations}


def node_save(state: RAGState) -> Dict[str, Any]:
    turn_id = str(uuid.uuid4())
    turn = {
        "turn_id": turn_id,
        "question": state["question"],
        "rewritten": state["rewritten_query"],
        "answer": state["answer"],
        "chunk_ids": [c.get("id", "") for c in state["reranked_chunks"]],
    }
    save_turn(state["session_id"], turn)
    return {"turn_id": turn_id}


# ── Graph assembly ────────────────────────────────────────────────────────────

def _build_graph() -> Any:
    g = StateGraph(RAGState)

    g.add_node("rewrite", node_rewrite)
    g.add_node("retrieve", node_retrieve)
    g.add_node("rerank", node_rerank)
    g.add_node("generate", node_generate)
    g.add_node("map_citations", node_map_citations)
    g.add_node("save", node_save)

    g.set_entry_point("rewrite")
    g.add_edge("rewrite", "retrieve")
    g.add_edge("retrieve", "rerank")
    g.add_edge("rerank", "generate")
    g.add_edge("generate", "map_citations")
    g.add_edge("map_citations", "save")
    g.add_edge("save", END)

    return g.compile()


_graph = None


def _get_graph():
    global _graph
    if _graph is None:
        _graph = _build_graph()
    return _graph


# ── Public entry point ────────────────────────────────────────────────────────

def run_rag(question: str, session_id: str = "default") -> dict:
    """
    Run the full RAG pipeline.

    Returns:
        {
            "answer": str,
            "citations": List[dict],
            "chunks": List[dict],  # reranked chunks (for eval)
            "rewritten_query": str,
            "turn_id": str,
        }
    """
    initial_state: RAGState = {
        "session_id": session_id,
        "question": question,
        "rewritten_query": question,
        "bm25_results": [],
        "vector_results": [],
        "merged_results": [],
        "reranked_chunks": [],
        "answer": "",
        "citations": [],
        "turn_id": "",
    }

    graph = _get_graph()
    final_state = graph.invoke(initial_state)

    return {
        "answer": final_state["answer"],
        "citations": final_state["citations"],
        "chunks": final_state["reranked_chunks"],
        "rewritten_query": final_state["rewritten_query"],
        "turn_id": final_state["turn_id"],
    }
