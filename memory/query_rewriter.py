"""
query_rewriter.py — LangGraph node that resolves pronouns in follow-up questions.
Uses prompts/rewriter_prompt.py for the LLM call.

Uses Google Gemini via langchain-google-genai.
"""

from __future__ import annotations

import os
from typing import List

from langchain_google_genai import ChatGoogleGenerativeAI
from prompts.rewriter_prompt import rewriter_prompt
from memory.session_store import get_history

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

NUM_PREDICT = int(os.getenv("REWRITER_MAX_OUTPUT_TOKENS", "100"))

_llm: ChatGoogleGenerativeAI | None = None


def _get_llm() -> ChatGoogleGenerativeAI:
    global _llm
    if _llm is None:
        if not GOOGLE_API_KEY:
            raise ValueError(
                "GOOGLE_API_KEY is not set. Add it to your .env file."
            )
        _llm = ChatGoogleGenerativeAI(
            model=GEMINI_MODEL,
            google_api_key=GOOGLE_API_KEY,
            temperature=0,
            max_output_tokens=NUM_PREDICT,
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

    response = chain.invoke({
        "history": history_str,
        "question": question,
    })

    raw = response.content if hasattr(response, "content") else str(response)
    rewritten = raw.strip().strip('"').strip("'")
    return rewritten if rewritten else question
