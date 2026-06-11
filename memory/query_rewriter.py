"""
query_rewriter.py — LangGraph node that resolves pronouns in follow-up questions.
Uses prompts/rewriter_prompt.py for the LLM call.
"""

from __future__ import annotations

import os
from typing import List

from langchain_ollama import OllamaLLM
from prompts.rewriter_prompt import rewriter_prompt
from memory.session_store import get_history

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

_llm: OllamaLLM | None = None


def _get_llm() -> OllamaLLM:
    global _llm
    if _llm is None:
        _llm = OllamaLLM(
            model=OLLAMA_MODEL,
            base_url=OLLAMA_BASE_URL,
            temperature=0,
        )
    return _llm


def _format_history(turns: List[dict]) -> str:
    if not turns:
        return "(No previous conversation)"
    lines = []
    for t in turns:
        lines.append(f"User: {t.get('question', '')}")
        lines.append(f"Assistant: {t.get('answer', '')[:300]}")
    return "\n".join(lines)


def rewrite_query(question: str, session_id: str) -> str:
    """
    Rewrite the question using conversation history.
    Returns the rewritten self-contained question string.
    """
    history = get_history(session_id)
    if not history:
        return question

    history_str = _format_history(history)
    chain = rewriter_prompt | _get_llm()

    rewritten = chain.invoke({
        "history": history_str,
        "question": question,
    })

    rewritten = rewritten.strip().strip('"').strip("'")
    return rewritten if rewritten else question
