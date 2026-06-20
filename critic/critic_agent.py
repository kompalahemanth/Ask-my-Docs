"""
critic_agent.py — LLM-based grounding checker.
Checks whether the generated answer is supported by retrieved chunks.
Returns verdict: "pass" or "fail" with a reason.

Uses Google Gemini via langchain-google-genai.
"""

from __future__ import annotations

import json
import os
import re
from typing import List

from langchain_google_genai import ChatGoogleGenerativeAI
from prompts.critic_prompt import critic_prompt

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

NUM_PREDICT = int(os.getenv("CRITIC_MAX_OUTPUT_TOKENS", "200"))
CONTEXT_TOKEN_BUDGET = int(os.getenv("CRITIC_CONTEXT_TOKEN_BUDGET", "2500"))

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


def _estimate_tokens(text: str) -> int:
    """Rough token estimate (~4 chars/token for English)."""
    return max(1, len(text) // 4)


def _build_context(chunks: List[dict]) -> str:
    """Build context block, staying within CONTEXT_TOKEN_BUDGET (best-first chunks)."""
    parts: List[str] = []
    used_tokens = 0

    for i, c in enumerate(chunks, 1):
        block = f"[Chunk {i} | Source: {c.get('source', 'unknown')}]\n{c['text']}"
        block_tokens = _estimate_tokens(block)

        if used_tokens + block_tokens > CONTEXT_TOKEN_BUDGET and parts:
            break

        parts.append(block)
        used_tokens += block_tokens

    return "\n\n---\n\n".join(parts)


def _parse_verdict(raw: str) -> dict:
    """Safely parse the JSON verdict from LLM output."""
    clean = re.sub(r"```(?:json)?", "", raw).strip()
    match = re.search(r"\{.*\}", clean, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass
    if "pass" in raw.lower():
        return {"verdict": "pass", "reason": "Parsed from unstructured output."}
    return {"verdict": "fail", "reason": raw.strip() or "Could not parse critic output."}


def evaluate(question: str, answer: str, chunks: List[dict]) -> dict:
    """
    Evaluate whether the answer is grounded in the retrieved chunks.

    Returns:
        {
            "verdict": "pass" | "fail",
            "reason": str
        }
    """
    if not answer.strip():
        return {"verdict": "fail", "reason": "Empty answer generated."}

    if not chunks:
        return {"verdict": "fail", "reason": "No chunks were retrieved."}

    context = _build_context(chunks)
    chain = critic_prompt | _get_llm()

    response = chain.invoke({
        "question": question,
        "context": context,
        "answer": answer,
    })

    raw = response.content if hasattr(response, "content") else str(response)
    return _parse_verdict(raw)
