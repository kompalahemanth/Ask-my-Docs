"""
rag_graph.py — LangGraph StateGraph with self-critiquing loop.

Nodes:
    rewrite        → resolves pronouns using conversation history
    retrieve       → hybrid BM25 + vector search (chunk_window expands on retry)
    rerank         → cross-encoder reranking
    generate       → LLM answer generation
    critic         → grounding check
    reformulate    → rewrites query on critic failure
    map_citations  → sentence → chunk mapping
    save           → persist turn to session store

Flow:
    rewrite → retrieve → rerank → generate → critic
                ↑                                │
                │         FAIL + retry < 2       │
                └──── reformulate ───────────────┘
                                FAIL + retry >= 2 → fallback → save
                                PASS              → map_citations → save
"""

from __future__ import annotations

import uuid
from typing import Any, Dict, List, TypedDict

from langgraph.graph import StateGraph, END

from memory.query_rewriter import rewrite_query
from memory.session_store import save_turn
from retrieval.bm25_retriever import bm25_search
from retrieval.vector_store import vector_search
from retrieval.hybrid import reciprocal_rank_fusion
from retrieval.reranker import rerank
from generation.generator import generate_answer
from generation.citation_mapper import map_citations
from critic.critic_agent import evaluate as critic_evaluate
from critic.reformulator import reformulate
from ingestion.embedder import embed_query

MAX_RETRIES = 2

# chunk window expands on each retry: attempt 0→5, 1→10, 2→20
CHUNK_WINDOWS = [5, 10, 20]

FALLBACK_ANSWER = (
    "I don't have enough information in the provided documents to answer that question."
)


# ── State ────────────────────────────────────────────────────────────────────

class RAGState(TypedDict):
    session_id:      str
    question:        str
    rewritten_query: str
    chunks:          List[dict]
    answer:          str
    critic_verdict:  str        # "pass" | "fail" | "fallback"
    critic_feedback: str
    retry_count:     int
    citations:       List[dict]
    turn_id:         str


# ── Nodes ────────────────────────────────────────────────────────────────────

def node_rewrite(state: RAGState) -> Dict[str, Any]:
    rewritten = rewrite_query(state["question"], state["session_id"])
    return {"rewritten_query": rewritten}


def node_retrieve(state: RAGState) -> Dict[str, Any]:
    q = state["rewritten_query"]
    window = CHUNK_WINDOWS[min(state["retry_count"], len(CHUNK_WINDOWS) - 1)]

    bm25_hits = bm25_search(q, top_k=window * 4)
    q_emb = embed_query(q)
    vector_hits = vector_search(q_emb, top_k=window * 4)
    merged = reciprocal_rank_fusion(bm25_hits, vector_hits, top_k=window * 4)

    return {"chunks": merged}


def node_rerank(state: RAGState) -> Dict[str, Any]:
    window = CHUNK_WINDOWS[min(state["retry_count"], len(CHUNK_WINDOWS) - 1)]
    top_chunks = rerank(state["rewritten_query"], state["chunks"], top_k=window)
    return {"chunks": top_chunks}


def node_generate(state: RAGState) -> Dict[str, Any]:
    answer = generate_answer(state["rewritten_query"], state["chunks"])
    return {"answer": answer}


def node_critic(state: RAGState) -> Dict[str, Any]:
    result = critic_evaluate(
        question=state["rewritten_query"],
        answer=state["answer"],
        chunks=state["chunks"],
    )
    return {
        "critic_verdict": result["verdict"],
        "critic_feedback": result["reason"],
    }


def node_reformulate(state: RAGState) -> Dict[str, Any]:
    new_query = reformulate(
        question=state["question"],
        previous_query=state["rewritten_query"],
        critic_feedback=state["critic_feedback"],
    )
    return {
        "rewritten_query": new_query,
        "retry_count": state["retry_count"] + 1,
    }


def node_fallback(state: RAGState) -> Dict[str, Any]:
    return {
        "answer": FALLBACK_ANSWER,
        "critic_verdict": "fallback",
        "citations": [],
    }


def node_map_citations(state: RAGState) -> Dict[str, Any]:
    citations = map_citations(state["answer"], state["chunks"])
    return {"citations": citations}


def node_save(state: RAGState) -> Dict[str, Any]:
    turn_id = str(uuid.uuid4())
    save_turn(
        state["session_id"],
        {
            "turn_id":     turn_id,
            "question":    state["question"],
            "rewritten":   state["rewritten_query"],
            "answer":      state["answer"],
            "chunk_ids":   [c.get("id", "") for c in state["chunks"]],
            "verdict":     state["critic_verdict"],
            "retry_count": state["retry_count"],
        },
    )
    return {"turn_id": turn_id}


# ── Conditional edges ────────────────────────────────────────────────────────

def route_after_critic(state: RAGState) -> str:
    if state["critic_verdict"] == "pass":
        return "map_citations"
    if state["retry_count"] < MAX_RETRIES:
        return "reformulate"
    return "fallback"


# ── Graph assembly ────────────────────────────────────────────────────────────

def _build_graph():
    g = StateGraph(RAGState)

    g.add_node("rewrite",       node_rewrite)
    g.add_node("retrieve",      node_retrieve)
    g.add_node("rerank",        node_rerank)
    g.add_node("generate",      node_generate)
    g.add_node("critic",        node_critic)
    g.add_node("reformulate",   node_reformulate)
    g.add_node("fallback",      node_fallback)
    g.add_node("map_citations", node_map_citations)
    g.add_node("save",          node_save)

    g.set_entry_point("rewrite")
    g.add_edge("rewrite",       "retrieve")
    g.add_edge("retrieve",      "rerank")
    g.add_edge("rerank",        "generate")
    g.add_edge("generate",      "critic")

    g.add_conditional_edges(
        "critic",
        route_after_critic,
        {
            "map_citations": "map_citations",
            "reformulate":   "reformulate",
            "fallback":      "fallback",
        },
    )

    g.add_edge("reformulate",   "retrieve")   # ← the cycle
    g.add_edge("fallback",      "save")
    g.add_edge("map_citations", "save")
    g.add_edge("save",          END)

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
    Run the full self-critiquing RAG pipeline.

    Returns:
        {
            "answer":          str,
            "citations":       List[dict],
            "chunks":          List[dict],
            "rewritten_query": str,
            "verdict":         str,   # "pass" | "fallback"
            "retry_count":     int,
            "turn_id":         str,
        }
    """
    initial: RAGState = {
        "session_id":      session_id,
        "question":        question,
        "rewritten_query": question,
        "chunks":          [],
        "answer":          "",
        "critic_verdict":  "",
        "critic_feedback": "",
        "retry_count":     0,
        "citations":       [],
        "turn_id":         "",
    }

    final = _get_graph().invoke(initial)

    return {
        "answer":          final["answer"],
        "citations":       final["citations"],
        "chunks":          final["chunks"],
        "rewritten_query": final["rewritten_query"],
        "verdict":         final["critic_verdict"],
        "retry_count":     final["retry_count"],
        "turn_id":         final["turn_id"],
    }
