"""
chunker.py — Robust document loader + text chunker.

Fixes:
- Reliable PDF extraction (PyMuPDF fallback)
- Prevents empty chunk output
- Better text cleaning
- Stable LangChain splitting
"""

from __future__ import annotations

import re
import fitz 
from pathlib import Path
from typing import List, Dict, Union

from langchain_text_splitters import RecursiveCharacterTextSplitter

# ---------------- CONFIG ----------------
CHUNK_SIZE = 512
CHUNK_OVERLAP = 50


# ---------------- LOADER ----------------
def _load_raw(file_path: Union[str, Path]) -> str:
    """
    Load raw text from PDF, Markdown, or TXT.
    Uses PyMuPDF for robust PDF extraction.
    """
    path = Path(file_path)
    suffix = path.suffix.lower()

    # -------- PDF LOADING (FIXED) --------
    if suffix == ".pdf":
        try:
              # PyMuPDF (BEST OPTION)

            doc = fitz.open(str(path))
            text_pages = []

            for page in doc:
                page_text = page.get_text("text")
                if page_text:
                    text_pages.append(page_text)

            return "\n\n".join(text_pages)

        except ImportError:
            # fallback to pypdf if PyMuPDF not installed
            try:
                import pypdf

                reader = pypdf.PdfReader(str(path))
                pages = [page.extract_text() or "" for page in reader.pages]
                return "\n\n".join(pages)

            except ImportError:
                raise ImportError(
                    "Install at least one PDF engine:\n"
                    "pip install pymupdf OR pip install pypdf"
                )

    # -------- TEXT FILES --------
    if suffix in {".md", ".txt", ".text"}:
        return path.read_text(encoding="utf-8", errors="ignore")

    raise ValueError(f"Unsupported file type: {suffix}")


# ---------------- CLEANER ----------------
def _clean_text(text: str) -> str:
    """
    Removes noise:
    - page numbers
    - repeated spaces
    - broken unicode
    """
    if not text:
        return ""

    text = re.sub(r"\n\s*\d+\s*\n", "\n", text)
    text = re.sub(r"Page\s+\d+(\s+of\s+\d+)?", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = text.replace("\u00a0", " ").replace("\u2028", "\n")

    return text.strip()


# ---------------- CHUNKER ----------------
def chunk_file(
    file_path: Union[str, Path],
    source_name: str | None = None
) -> List[Dict]:
    """
    Load → clean → split into chunks.

    Returns:
    [
        {
            "text": str,
            "source": str,
            "chunk_index": int
        }
    ]
    """

    path = Path(file_path)
    source = source_name or path.name

    raw_text = _load_raw(path)
    cleaned_text = _clean_text(raw_text)

    # 🔥 IMPORTANT SAFETY CHECK
    if not cleaned_text.strip():
        print(f"[chunker] WARNING: Empty text extracted from {source}")
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", " ", ""],
    )

    chunks = splitter.split_text(cleaned_text)

    # Filter empty chunks safely
    result = []
    for i, chunk in enumerate(chunks):
        chunk = chunk.strip()
        if chunk:
            result.append({
                "text": chunk,
                "source": source,
                "chunk_index": i
            })

    print(f"[chunker] {source} → {len(result)} chunks")

    return result