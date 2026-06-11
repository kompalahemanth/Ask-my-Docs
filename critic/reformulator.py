"""
reformulator.py — rewrites the search query after a critic failure.
Uses the critic feedback to produce a better retrieval query.
"""

from __future__ import annotations

import os

from langchain_ollama import OllamaLLM
from prompts.reformulator_prompt import reformulator_prompt

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

_llm: OllamaLLM | None = None


def _get_llm() -> OllamaLLM:
    global _llm
    if _llm is None:
        _llm = OllamaLLM(
            model=OLLAMA_MODEL,
            base_url=OLLAMA_BASE_URL,
            temperature=0.3,
        )
    return _llm


def reformulate(
    question: str,
    previous_query: str,
    critic_feedback: str,
) -> str:
    """
    Reformulate the search query based on critic feedback.

    Returns a new query string to use for the next retrieval attempt.
    """
    chain = reformulator_prompt | _get_llm()

    new_query = chain.invoke({
        "question": question,
        "critic_feedback": critic_feedback,
        "previous_query": previous_query,
    })

    new_query = new_query.strip().strip('"').strip("'")
    return new_query if new_query else question
