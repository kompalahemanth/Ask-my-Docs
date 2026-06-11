"""
critic_agent.py — LLM-based grounding checker.
Checks whether the generated answer is supported by retrieved chunks.
Returns verdict: "pass" or "fail" with a reason.
"""

from __future__ import annotations

import json
import os
import re
from typing import List

from langchain_ollama import OllamaLLM
from prompts.critic_prompt import critic_prompt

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


def _build_context(chunks: List[dict]) -> str:
    parts = []
    for i, c in enumerate(chunks, 1):
        parts.append(f"[Chunk {i} | Source: {c.get('source', 'unknown')}]\n{c['text']}")
    return "\n\n---\n\n".join(parts)


def _parse_verdict(raw: str) -> dict:
    """Safely parse the JSON verdict from LLM output."""
    # Strip markdown code fences if present
    clean = re.sub(r"```(?:json)?", "", raw).strip()
    # Extract first JSON object
    match = re.search(r"\{.*\}", clean, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass
    # Fallback: look for verdict keyword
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

    raw = chain.invoke({
        "question": question,
        "context": context,
        "answer": answer,
    })

    return _parse_verdict(raw)
