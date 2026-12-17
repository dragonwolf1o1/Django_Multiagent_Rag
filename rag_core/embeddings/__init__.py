"""Factories that build the configured embedder / reranker backends."""

from __future__ import annotations

from rag_core.config import Settings, apply_runtime_environment
from rag_core.embeddings.base import ImageEmbedder, Reranker, TextEmbedder


def build_text_embedder(s: Settings) -> TextEmbedder:
    apply_runtime_environment(s)
    if s.embedding_backend == "hash":
        from rag_core.embeddings.hashing import HashTextEmbedder

        return HashTextEmbedder(s.hash_text_dim)
    from rag_core.embeddings.local_models import SentenceTransformerTextEmbedder

    return SentenceTransformerTextEmbedder(s)


def build_image_embedder(s: Settings) -> ImageEmbedder:
    apply_runtime_environment(s)
    if s.embedding_backend == "hash":
        from rag_core.embeddings.hashing import HashImageEmbedder

        return HashImageEmbedder(s.hash_image_dim)
    from rag_core.embeddings.local_models import SentenceTransformerImageEmbedder

    return SentenceTransformerImageEmbedder(s)


def build_reranker(s: Settings) -> Reranker:
    apply_runtime_environment(s)
    if s.embedding_backend == "hash" or s.reranker_backend == "none":
        from rag_core.embeddings.local_models import NoopReranker

        return NoopReranker()
    from rag_core.embeddings.local_models import CrossEncoderReranker

    return CrossEncoderReranker(s)
