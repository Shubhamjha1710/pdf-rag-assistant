"""Small in-memory vector ranking helpers."""

import math
from collections.abc import Sequence

from pdf_rag_assistant.documents import DocumentChunk


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise ValueError("Embedding vectors must have the same dimensions.")

    dot_product = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot_product / (left_norm * right_norm)


def rank_chunks(
    chunks: Sequence[DocumentChunk],
    chunk_embeddings: Sequence[Sequence[float]],
    query_embedding: Sequence[float],
    limit: int = 5,
) -> list[tuple[DocumentChunk, float]]:
    if len(chunks) != len(chunk_embeddings):
        raise ValueError("Each document chunk must have one embedding.")
    if limit < 1:
        return []

    ranked = [
        (chunk, cosine_similarity(embedding, query_embedding))
        for chunk, embedding in zip(chunks, chunk_embeddings)
    ]
    return sorted(ranked, key=lambda item: item[1], reverse=True)[:limit]
