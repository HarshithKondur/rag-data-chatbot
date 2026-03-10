"""
FAISS-backed vector store with sentence-transformer embeddings.
"""
from __future__ import annotations

from typing import List

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from utils.document_processor import DocumentChunk

# Lightweight model — fast and effective for semantic search
_EMBED_MODEL = "all-MiniLM-L6-v2"


class VectorStore:
    def __init__(self, model_name: str = _EMBED_MODEL) -> None:
        self._model = SentenceTransformer(model_name)
        self._dim = self._model.get_sentence_embedding_dimension()
        self._index = faiss.IndexFlatIP(self._dim)   # inner-product (cosine after norm)
        self._chunks: List[DocumentChunk] = []

    # ------------------------------------------------------------------
    # Building the index
    # ------------------------------------------------------------------

    def add_documents(self, chunks: List[DocumentChunk]) -> None:
        """Embed chunks and add them to the FAISS index."""
        if not chunks:
            return

        texts = [c.text for c in chunks]
        embeddings = self._embed(texts)

        self._index.add(embeddings)
        self._chunks.extend(chunks)

    # ------------------------------------------------------------------
    # Querying
    # ------------------------------------------------------------------

    def similarity_search(self, query: str, k: int = 4) -> List[dict]:
        """Return the top-k most relevant chunks for the given query."""
        if self._index.ntotal == 0:
            return []

        k = min(k, self._index.ntotal)
        q_vec = self._embed([query])
        scores, indices = self._index.search(q_vec, k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            chunk = self._chunks[idx]
            results.append(
                {
                    "text": chunk.text,
                    "document": chunk.document,
                    "chunk_id": chunk.chunk_id,
                    "score": float(score),
                }
            )
        return results

    @property
    def total_chunks(self) -> int:
        return self._index.ntotal

    @property
    def indexed_documents(self) -> List[str]:
        seen = []
        for chunk in self._chunks:
            if chunk.document not in seen:
                seen.append(chunk.document)
        return seen

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _embed(self, texts: List[str]) -> np.ndarray:
        vecs = self._model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
        return vecs.astype("float32")
