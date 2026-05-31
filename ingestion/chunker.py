"""
chunker.py — splits raw document text into overlapping chunks.
Uses LangChain RecursiveCharacterTextSplitter with natural boundaries.
chunk_size=512 tokens, chunk_overlap=50 tokens.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import List

from langchain_text_splitters import RecursiveCharacterTextSplitter

CHUNK_SIZE = 512
CHUNK_OVERLAP = 50


def _load_raw(file_path: str | Path) -> str:
    """Load raw text from PDF, Markdown, or plain-text file."""
    path = Path(file_path)
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        try:
            import pypdf  # type: ignore

            reader = pypdf.PdfReader(str(path))
            pages = [page.extract_text() or "" for page in reader.pages]
            return "\n\n".join(pages)
        except ImportError:
            raise ImportError("Install pypdf: pip install pypdf")

    if suffix in {".md", ".txt", ".text"}:
        return path.read_text(encoding="utf-8", errors="ignore")

    raise ValueError(f"Unsupported file type: {suffix}. Supported: .pdf, .md, .txt")


def _clean_text(text: str) -> str:
    """Light noise removal: collapse excessive whitespace, strip page numbers."""
    # Remove standalone page numbers like "\n12\n" or "Page 12"
    text = re.sub(r"\n\s*\d+\s*\n", "\n", text)
    text = re.sub(r"Page\s+\d+\s+of\s+\d+", "", text, flags=re.IGNORECASE)
    # Collapse 3+ blank lines into 2
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Normalize unicode spaces
    text = text.replace("\u00a0", " ").replace("\u2028", "\n")
    return text.strip()


def chunk_file(file_path: str | Path, source_name: str | None = None) -> List[dict]:
    """
    Load a file, clean it, and split into chunks.

    Returns a list of dicts:
        {
            "text": str,
            "source": str,          # file name
            "chunk_index": int,     # position within the document
        }
    """
    path = Path(file_path)
    source = source_name or path.name
    raw = _load_raw(path)
    cleaned = _clean_text(raw)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", " ", ""],
        length_function=len,
    )

    texts = splitter.split_text(cleaned)

    return [
        {"text": t.strip(), "source": source, "chunk_index": i}
        for i, t in enumerate(texts)
        if t.strip()
    ]
