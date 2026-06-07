"""
generator.py — LangChain chain that calls Ollama with the RAG prompt.
Supports both streaming and non-streaming modes.
"""

from __future__ import annotations

import os
from typing import Generator, List

from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate

from generation.prompts import SYSTEM_PROMPT, USER_TEMPLATE

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

_llm: Ollama | None = None
_llm_stream: Ollama | None = None


def _get_llm(streaming: bool = False) -> Ollama:
    global _llm, _llm_stream
    if streaming:
        if _llm_stream is None:
            _llm_stream = OllamaLLM(
                model=OLLAMA_MODEL,
                base_url=OLLAMA_BASE_URL,
                temperature=0.1,
                streaming=True,
            )
        return _llm_stream
    else:
        if _llm is None:
            _llm = OllamaLLM(
                model=OLLAMA_MODEL,
                base_url=OLLAMA_BASE_URL,
                temperature=0.1,
            )
        return _llm


def _build_context(chunks: List[dict]) -> str:
    parts = []
    for i, c in enumerate(chunks, 1):
        source = c.get("source", "unknown")
        parts.append(f"[Passage {i} | Source: {source}]\n{c['text']}")
    return "\n\n---\n\n".join(parts)


def _build_chain(streaming: bool = False):
    prompt = ChatPromptTemplate.from_messages(
        [
            SystemMessagePromptTemplate.from_template(SYSTEM_PROMPT),
            HumanMessagePromptTemplate.from_template(USER_TEMPLATE),
        ]
    )
    return prompt | _get_llm(streaming=streaming)


def generate_answer(question: str, chunks: List[dict]) -> str:
    """Generate a complete answer (non-streaming)."""
    context = _build_context(chunks)
    chain = _build_chain(streaming=False)
    return chain.invoke({"context": context, "question": question})


def generate_answer_stream(question: str, chunks: List[dict]) -> Generator[str, None, None]:
    """Stream the answer token by token."""
    context = _build_context(chunks)
    chain = _build_chain(streaming=True)
    for token in chain.stream({"context": context, "question": question}):
        yield token
