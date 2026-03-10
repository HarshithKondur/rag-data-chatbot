"""
Claude API integration for answer generation from retrieved context.
"""
from __future__ import annotations

from typing import List

import anthropic

_MODEL = "claude-sonnet-4-6"
_MAX_TOKENS = 1024

_SYSTEM_PROMPT = """You are a helpful assistant that answers questions based strictly on the provided document excerpts.

Guidelines:
- Answer only using information from the provided context.
- If the context does not contain enough information to answer the question, say so clearly.
- Be concise and accurate.
- When referencing specific information, mention which document it came from.
- Do not fabricate or infer information beyond what is explicitly in the context."""


def _build_context_block(chunks: List[dict]) -> str:
    parts = []
    for i, chunk in enumerate(chunks, 1):
        parts.append(
            f"[Excerpt {i} — from '{chunk['document']}', section {chunk['chunk_id'] + 1}]\n"
            f"{chunk['text']}"
        )
    return "\n\n---\n\n".join(parts)


def generate_answer(question: str, context_chunks: List[dict], api_key: str) -> str:
    """Call Claude with the retrieved context and return the generated answer."""
    if not context_chunks:
        return "I couldn't find relevant information in the uploaded documents to answer your question."

    client = anthropic.Anthropic(api_key=api_key)
    context_block = _build_context_block(context_chunks)

    user_message = (
        f"Based on the following document excerpts, please answer the question.\n\n"
        f"=== DOCUMENT EXCERPTS ===\n{context_block}\n\n"
        f"=== QUESTION ===\n{question}"
    )

    message = client.messages.create(
        model=_MODEL,
        max_tokens=_MAX_TOKENS,
        system=_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_message}],
    )

    return message.content[0].text
