"""
Document processing utilities: extract text from PDF/TXT/CSV files and chunk them.
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

import pandas as pd
import pypdf
import streamlit as st


@dataclass
class DocumentChunk:
    text: str
    document: str          # original filename
    chunk_id: int          # sequential index within the document
    start_char: int = 0    # approximate char offset in original doc
    metadata: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Text extractors
# ---------------------------------------------------------------------------

def _extract_pdf(file_bytes: bytes, filename: str) -> str:
    reader = pypdf.PdfReader(io.BytesIO(file_bytes))
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            pages.append(f"[Page {i + 1}]\n{text}")
    return "\n\n".join(pages)


def _extract_txt(file_bytes: bytes) -> str:
    return file_bytes.decode("utf-8", errors="replace")


def _extract_csv(file_bytes: bytes, filename: str) -> str:
    df = pd.read_csv(io.BytesIO(file_bytes))
    lines = [f"CSV file: {filename}", f"Columns: {', '.join(df.columns.tolist())}",
             f"Rows: {len(df)}", ""]
    # Convert each row to a readable sentence
    for _, row in df.iterrows():
        row_text = " | ".join(f"{col}: {val}" for col, val in row.items())
        lines.append(row_text)
    return "\n".join(lines)


def extract_text(file_bytes: bytes, filename: str) -> str:
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        return _extract_pdf(file_bytes, filename)
    elif ext == ".txt":
        return _extract_txt(file_bytes)
    elif ext == ".csv":
        return _extract_csv(file_bytes, filename)
    return ""


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

def chunk_text(
    text: str,
    document: str,
    chunk_size: int = 500,
    overlap: int = 100,
) -> List[DocumentChunk]:
    """Split text into overlapping chunks of ~chunk_size characters."""
    words = text.split()
    if not words:
        return []

    chunks: List[DocumentChunk] = []
    chunk_id = 0
    i = 0

    # Rough word-based chunking; chunk_size refers to approximate char count
    current_words: List[str] = []
    current_chars = 0

    def flush(start_word_idx: int) -> None:
        nonlocal chunk_id
        chunk_text_str = " ".join(current_words).strip()
        if chunk_text_str:
            chunks.append(
                DocumentChunk(
                    text=chunk_text_str,
                    document=document,
                    chunk_id=chunk_id,
                    start_char=start_word_idx,
                )
            )
            chunk_id += 1

    start_word_idx = 0
    while i < len(words):
        word = words[i]
        current_words.append(word)
        current_chars += len(word) + 1  # +1 for space

        if current_chars >= chunk_size:
            flush(start_word_idx)
            # Slide back by overlap
            overlap_word_count = max(1, overlap // 6)  # ~6 chars/word average
            keep = current_words[-overlap_word_count:]
            start_word_idx = i - overlap_word_count + 1
            current_words = keep
            current_chars = sum(len(w) + 1 for w in keep)

        i += 1

    flush(start_word_idx)
    return chunks


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def process_documents(uploaded_files) -> List[DocumentChunk]:
    """Process a list of Streamlit UploadedFile objects into chunks."""
    all_chunks: List[DocumentChunk] = []
    for uf in uploaded_files:
        file_bytes = uf.read()
        filename = uf.name
        try:
            text = extract_text(file_bytes, filename)
            if not text.strip():
                st.warning(f"No text extracted from {filename}. Skipping.")
                continue
            chunks = chunk_text(text, filename)
            all_chunks.extend(chunks)
        except Exception as exc:
            st.error(f"Error processing {filename}: {exc}")
    return all_chunks


def process_local_files(file_paths: List[Path]) -> List[DocumentChunk]:
    """Process local files (used for sample docs)."""
    all_chunks: List[DocumentChunk] = []
    for path in file_paths:
        try:
            file_bytes = path.read_bytes()
            text = extract_text(file_bytes, path.name)
            if not text.strip():
                continue
            chunks = chunk_text(text, path.name)
            all_chunks.extend(chunks)
        except Exception as exc:
            st.error(f"Error processing {path.name}: {exc}")
    return all_chunks
