"""
reformulator.py — rewrites the search query after a critic failure.
Uses the critic feedback to produce a better retrieval query.

Uses Google Gemini via langchain-google-genai.
"""

from __future__ import annotations

import os

from langchain_google_genai import ChatGoogleGenerativeAI
from prompts.reformulator_prompt import reformulator_prompt

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

NUM_PREDICT = int(os.getenv("REFORMULATOR_MAX_OUTPUT_TOKENS", "100"))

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
            temperature=0.3,
            max_output_tokens=NUM_PREDICT,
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

    response = chain.invoke({
        "question": question,
        "critic_feedback": critic_feedback,
        "previous_query": previous_query,
    })

    raw = response.content if hasattr(response, "content") else str(response)
    new_query = raw.strip().strip('"').strip("'")
    return new_query if new_query else question
