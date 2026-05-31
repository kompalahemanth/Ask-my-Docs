"""
query_rewriter.py — LangGraph node that injects conversation history into the query,
resolving pronouns like "it", "that", "the same rule", "those", etc.
"""

from __future__ import annotations

from typing import List

from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate

from memory.session_store import get_history

REWRITE_PROMPT = PromptTemplate.from_template(
    """You are a query rewriter for a document Q&A system.

Given the conversation history and a new follow-up question, rewrite the follow-up
question to be fully self-contained — resolve all pronouns and references.

Rules:
- If the question is already self-contained, return it unchanged.
- Do NOT answer the question. Only rewrite it.
- Output ONLY the rewritten question. No preamble, no explanation.

Conversation history:
{history}

Follow-up question: {question}

Rewritten question:"""
)

_llm: Ollama | None = None


def _get_llm() -> Ollama:
    global _llm
    if _llm is None:
        import os
        model = os.getenv("OLLAMA_MODEL", "llama3")
        _llm = OllamaLLM(model=model, temperature=0)
    return _llm


def _format_history(turns: List[dict]) -> str:
    if not turns:
        return "(No previous conversation)"
    lines = []
    for t in turns:
        lines.append(f"User: {t.get('question', '')}")
        lines.append(f"Assistant: {t.get('answer', '')[:300]}")  # truncate long answers
    return "\n".join(lines)


def rewrite_query(question: str, session_id: str) -> str:
    """
    Rewrite the question using conversation history.
    Returns the rewritten (self-contained) question string.
    """
    history = get_history(session_id)
    if not history:
        return question  # nothing to resolve

    history_str = _format_history(history)
    chain = REWRITE_PROMPT | _get_llm()

    rewritten = chain.invoke({"history": history_str, "question": question})
    rewritten = rewritten.strip().strip('"').strip("'")

    # Safety: if LLM returned empty string, fall back
    return rewritten if rewritten else question
