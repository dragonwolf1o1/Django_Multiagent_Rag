"""Query-time retrieval. Always scoped to a single owner."""

from __future__ import annotations

from collections.abc import Sequence

from rag_core.config import Settings
from rag_core.embeddings.base import ImageEmbedder, Reranker, TextEmbedder
from rag_core.embeddings.sparse import sparse_query
from rag_core.security.text import clean_text
from rag_core.types import Hit, RetrievalResult
from rag_core.vectorstore.qdrant_store import QdrantStore


class Retriever:
    def __init__(
        self,
        settings: Settings,
        text_embedder: TextEmbedder,
        image_embedder: ImageEmbedder,
        reranker: Reranker,
        store: QdrantStore,
    ):
        self.s = settings
        self.text_embedder = text_embedder
        self.image_embedder = image_embedder
        self.reranker = reranker
        self.store = store

    def search(
        self,
        query: str,
        owner_id: str,
        *,
        top_k: int | None = None,
        doc_ids: Sequence[str] | None = None,
        include_images: bool = True,
    ) -> RetrievalResult:
        query = clean_text(query)[: self.s.max_query_chars]
        k = top_k or self.s.top_k

        dense = self.text_embedder.embed_query(query)
        sp_idx, sp_val = sparse_query(query)
        candidates = self.store.search_text(
            dense,
            sp_idx,
            sp_val,
            owner_id=owner_id,
            limit=max(self.s.rerank_candidates, k),
            doc_ids=doc_ids,
        )
        text_hits = self.reranker.rerank(query, candidates, k)

        image_hits: list[Hit] = []
        if include_images and self.s.image_top_k > 0:
            found = self.store.search_images(
                self.image_embedder.embed_text(query),
                owner_id=owner_id,
                limit=self.s.image_top_k,
                doc_ids=doc_ids,
            )
            image_hits = [h for h in found if h.score >= self.s.image_min_score]
        return RetrievalResult(text_hits, image_hits)

    def search_by_image(
        self, image: bytes, owner_id: str, *, top_k: int = 5, doc_ids: Sequence[str] | None = None
    ) -> list[Hit]:
        vec = self.image_embedder.embed_images([image])[0]
        return self.store.search_images(vec, owner_id=owner_id, limit=top_k, doc_ids=doc_ids)
