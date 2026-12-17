"""RAGService: the single facade that Django (write path) and FastAPI (read path) both use."""

from __future__ import annotations

import asyncio
import base64
import logging
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from rag_core.assets import AssetStore, safe_id
from rag_core.config import Settings, apply_runtime_environment, get_settings
from rag_core.embeddings import build_image_embedder, build_reranker, build_text_embedder
from rag_core.exceptions import InvalidDocument, RAGError
from rag_core.generation.ollama import OllamaClient
from rag_core.generation.prompts import NO_ANSWER, build_messages
from rag_core.generation.vision import VisionHelper
from rag_core.ingestion.pipeline import IngestionPipeline
from rag_core.retrieval.retriever import Retriever
from rag_core.security.text import clean_text
from rag_core.types import Hit, IngestResult, RetrievalResult
from rag_core.vectorstore.qdrant_store import QdrantStore

log = logging.getLogger(__name__)


@dataclass(slots=True)
class PreparedQuery:
    result: RetrievalResult
    messages: list[dict[str, Any]]
    model: str
    empty: bool

    @property
    def used_vision(self) -> bool:
        return bool(self.result.image_hits) and any("images" in m for m in self.messages)


@dataclass(slots=True)
class Answer:
    text: str
    result: RetrievalResult
    model: str
    used_vision: bool


class RAGService:
    def __init__(
        self,
        settings: Settings,
        *,
        text_embedder,
        image_embedder,
        reranker,
        store: QdrantStore,
        llm,
        assets: AssetStore,
    ):
        self.s = settings
        self.store = store
        self.llm = llm
        self.assets = assets
        self.retriever = Retriever(settings, text_embedder, image_embedder, reranker, store)
        self.pipeline = IngestionPipeline(
            settings, text_embedder, image_embedder, store, assets, VisionHelper(llm, settings)
        )
        self._inference_sem = asyncio.Semaphore(settings.max_concurrent_inference)
        self._generation_sem = asyncio.Semaphore(settings.max_concurrent_generation)

    @classmethod
    def from_settings(cls, settings: Settings | None = None, *, llm=None) -> RAGService:
        s = settings or get_settings()
        apply_runtime_environment(s)
        text_embedder = build_text_embedder(s)
        image_embedder = build_image_embedder(s)
        store = QdrantStore(s, text_embedder.dim, image_embedder.dim)
        store.ensure_collections()  # fail fast if Qdrant is down or dimensions changed
        return cls(
            s,
            text_embedder=text_embedder,
            image_embedder=image_embedder,
            reranker=build_reranker(s),
            store=store,
            llm=llm or OllamaClient(s),
            assets=AssetStore(s.asset_dir),
        )

    # ------------------------------------------------------------- write path (sync)
    def ingest_file(self, path: Path | str, *, owner_id: str, doc_id: str, filename: str) -> IngestResult:
        return self.pipeline.ingest(Path(path), owner_id=owner_id, doc_id=doc_id, filename=filename)

    def delete_document(self, owner_id: str, doc_id: str) -> None:
        owner_id, doc_id = safe_id(owner_id, "owner"), safe_id(doc_id, "document")
        self.store.delete_document(owner_id, doc_id)
        self.assets.delete_document(owner_id, doc_id)

    # -------------------------------------------------------------- read path (sync)
    def search(
        self,
        query: str,
        owner_id: str,
        *,
        top_k: int | None = None,
        doc_ids: Sequence[str] | None = None,
        include_images: bool = True,
    ) -> RetrievalResult:
        return self.retriever.search(
            query, owner_id, top_k=top_k, doc_ids=doc_ids, include_images=include_images
        )

    def search_by_image(self, image: bytes, owner_id: str, *, top_k: int = 5) -> list[Hit]:
        return self.retriever.search_by_image(image, owner_id, top_k=top_k)

    def get_image_hit(self, image_id: str, owner_id: str) -> Hit | None:
        return self.store.get_image(image_id, owner_id)

    def _prepare(
        self,
        question: str,
        owner_id: str,
        top_k: int | None,
        doc_ids: Sequence[str] | None,
        include_images: bool,
        use_vision: bool | None,
    ) -> PreparedQuery:
        s = self.s
        question = clean_text(question)[: s.max_query_chars]
        result = self.retriever.search(
            question, owner_id, top_k=top_k, doc_ids=doc_ids, include_images=include_images
        )
        if result.empty:
            return PreparedQuery(result, [], s.llm_model, True)

        kept, used = [], 0  # honour the context budget so cited numbers match what the model saw
        for hit in result.text_hits:
            size = len(hit.text or "")
            if kept and used + size > s.max_context_chars:
                break
            kept.append(hit)
            used += size
        result.text_hits = kept

        attached: list[Hit] = []
        b64: list[str] = []
        vision = s.vision_in_answers if use_vision is None else use_vision
        if vision:
            for hit in result.image_hits[: s.max_vision_images]:
                try:
                    data = self.assets.read(hit.asset_key or "")
                except (OSError, InvalidDocument):
                    continue
                attached.append(hit)
                b64.append(base64.b64encode(data).decode())
            result.image_hits = attached

        messages = build_messages(
            question, result.text_hits, attached, image_b64=b64, max_context_chars=s.max_context_chars
        )
        return PreparedQuery(result, messages, s.vlm_model if attached else s.llm_model, False)

    # ------------------------------------------------------------- read path (async)
    async def _in_thread(self, fn, *args, **kwargs):
        async with self._inference_sem:
            return await asyncio.to_thread(fn, *args, **kwargs)

    async def aprepare(
        self,
        question: str,
        owner_id: str,
        *,
        top_k: int | None = None,
        doc_ids: Sequence[str] | None = None,
        include_images: bool = True,
        use_vision: bool | None = None,
    ) -> PreparedQuery:
        return await self._in_thread(
            self._prepare, question, owner_id, top_k, doc_ids, include_images, use_vision
        )

    async def agenerate(self, prepared: PreparedQuery) -> str:
        if prepared.empty:
            return NO_ANSWER
        async with self._generation_sem:
            text = await self.llm.chat(prepared.model, prepared.messages)
        return text.strip()

    async def agenerate_stream(self, prepared: PreparedQuery) -> AsyncIterator[str]:
        if prepared.empty:
            yield NO_ANSWER
            return
        async with self._generation_sem:
            async for token in self.llm.chat_stream(prepared.model, prepared.messages):
                yield token

    async def aanswer(self, question: str, owner_id: str, **kwargs) -> Answer:
        prepared = await self.aprepare(question, owner_id, **kwargs)
        text = await self.agenerate(prepared)
        return Answer(text, prepared.result, prepared.model, prepared.used_vision)

    async def asearch(self, query: str, owner_id: str, **kwargs) -> RetrievalResult:
        return await self._in_thread(self.search, query, owner_id, **kwargs)

    async def asearch_by_image(self, image: bytes, owner_id: str, *, top_k: int = 5) -> list[Hit]:
        return await self._in_thread(self.search_by_image, image, owner_id, top_k=top_k)

    async def aget_image_hit(self, image_id: str, owner_id: str) -> Hit | None:
        return await asyncio.to_thread(self.get_image_hit, image_id, owner_id)

    async def ahealth(self) -> dict[str, bool]:
        def _qdrant() -> bool:
            try:
                return self.store.ping()
            except RAGError:
                return False

        qdrant, ollama = await asyncio.gather(asyncio.to_thread(_qdrant), self.llm.aping())
        return {"vector_db": qdrant, "llm": bool(ollama)}

    async def aclose(self) -> None:
        await self.llm.aclose()


@lru_cache
def get_service() -> RAGService:
    """Process-wide singleton. Loads models once; call from worker / API startup."""
    return RAGService.from_settings()
