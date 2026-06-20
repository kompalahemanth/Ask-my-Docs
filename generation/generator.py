"""
generator.py — LangChain chain that calls Google Gemini for answer generation.
Uses prompts/generator_prompt.py for the LLM call.
Supports both streaming and non-streaming modes.

Tuned for accuracy:
  - temperature=0           → deterministic, sticks to context facts
  - max_output_tokens=400   → caps rambling, bounds latency/cost
  - token-budget trimming   → if chunks exceed the context budget, drop the
                              lowest-ranked ones instead of overflowing the
                              prompt
"""

from __future__ import annotations

import os
from typing import Generator, List

from langchain_google_genai import ChatGoogleGenerativeAI
from prompts.generator_prompt import generator_prompt

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

NUM_PREDICT = int(os.getenv("GEN_MAX_OUTPUT_TOKENS", "400"))
CONTEXT_TOKEN_BUDGET = int(os.getenv("GEN_CONTEXT_TOKEN_BUDGET", "2500"))

NO_CONTEXT_ANSWER = (
    "I don't have enough information in the provided documents to answer that."
)

_llm: ChatGoogleGenerativeAI | None = None
_llm_stream: ChatGoogleGenerativeAI | None = None


def _get_llm(streaming: bool = False) -> ChatGoogleGenerativeAI:
    global _llm, _llm_stream
    if not GOOGLE_API_KEY:
        raise ValueError(
            "GOOGLE_API_KEY is not set. Add it to your .env file."
        )

    if streaming:
        if _llm_stream is None:
            _llm_stream = ChatGoogleGenerativeAI(
                model=GEMINI_MODEL,
                google_api_key=GOOGLE_API_KEY,
                temperature=0,
                max_output_tokens=NUM_PREDICT,
                top_p=0.9,
            )
        return _llm_stream
    else:
        if _llm is None:
            _llm = ChatGoogleGenerativeAI(
                model=GEMINI_MODEL,
                google_api_key=GOOGLE_API_KEY,
                temperature=0,
                max_output_tokens=NUM_PREDICT,
                top_p=0.9,
            )
        return _llm


def _estimate_tokens(text: str) -> int:
    """Rough token estimate (~4 chars/token for English)."""
    return max(1, len(text) // 4)


def _build_context(chunks: List[dict]) -> str:
    """
    Build the context block from chunks, staying within CONTEXT_TOKEN_BUDGET.

    Chunks are assumed to already be sorted best-first (post-rerank).
    We greedily add chunks until the budget would be exceeded, so the
    highest-ranked chunks are always preserved.
    """
    parts: List[str] = []
    used_tokens = 0

    for i, c in enumerate(chunks, 1):
        source = c.get("source", "unknown")
        block = f"[Passage {i} | Source: {source}]\n{c['text']}"
        block_tokens = _estimate_tokens(block)

        if used_tokens + block_tokens > CONTEXT_TOKEN_BUDGET and parts:
            break

        parts.append(block)
        used_tokens += block_tokens

    return "\n\n---\n\n".join(parts)


def generate_answer(question: str, chunks: List[dict]) -> str:
    """Generate a complete answer (non-streaming)."""
    if not chunks:
        return NO_CONTEXT_ANSWER

    context = _build_context(chunks)
    chain = generator_prompt | _get_llm(streaming=False)
    response = chain.invoke({"context": context, "question": question})
    raw = response.content if hasattr(response, "content") else str(response)
    return raw.strip()


def generate_answer_stream(question: str, chunks: List[dict]) -> Generator[str, None, None]:
    """Stream the answer token by token."""
    if not chunks:
        yield NO_CONTEXT_ANSWER
        return

    context = _build_context(chunks)
    chain = generator_prompt | _get_llm(streaming=True)
    for chunk in chain.stream({"context": context, "question": question}):
        token = chunk.content if hasattr(chunk, "content") else str(chunk)
        if token:
            yield token
