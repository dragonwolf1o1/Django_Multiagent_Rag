"""Ingestion: validate -> parse -> (images: embed, store, caption) -> chunk -> embed -> upsert.

Idempotent: point ids are deterministic and any previous vectors for the document are removed
first, so retrying a failed task or re-indexing a document is always safe.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TypeVar

from rag_core.assets import AssetStore, safe_id
from rag_core.config import Settings
from rag_core.embeddings.base import ImageEmbedder, TextEmbedder
from rag_core.embeddings.sparse import sparse_document
from rag_core.exceptions import UpstreamUnavailable
from rag_core.generation.vision import VisionHelper
from rag_core.ingestion.chunking import chunk_blocks
from rag_core.ingestion.parsers import parse_document
from rag_core.security.files import sanitize_filename, validate_file
from rag_core.types import ImagePoint, IngestResult, TextBlock, TextPoint
from rag_core.vectorstore.qdrant_store import QdrantStore

log = logging.getLogger(__name__)
_NS = uuid.UUID("6f0f3a52-8b4e-4f0e-9a52-5d6a6c1e7a11")
T = TypeVar("T")


def _batched(items: Sequence[T], n: int) -> Iterator[Sequence[T]]:
    for i in range(0, len(items), n):
        yield items[i : i + n]


class IngestionPipeline:
    def __init__(
        self,
        settings: Settings,
        text_embedder: TextEmbedder,
        image_embedder: ImageEmbedder,
        store: QdrantStore,
        assets: AssetStore,
        vision: VisionHelper | None,
    ):
        self.s = settings
        self.text_embedder = text_embedder
        self.image_embedder = image_embedder
        self.store = store
        self.assets = assets
        self.vision = vision

    def ingest(self, path: Path, *, owner_id: str, doc_id: str, filename: str) -> IngestResult:
        owner_id, doc_id = safe_id(owner_id, "owner"), safe_id(doc_id, "document")
        filename = sanitize_filename(filename)
        warnings: list[str] = []

        with open(path, "rb") as fh:  # re-validate: never trust that the caller already did
            validated = validate_file(
                fh,
                filename,
                max_bytes=self.s.max_upload_bytes,
                max_image_pixels=self.s.max_image_pixels,
            )

        want_ocr = bool(self.vision and self.s.ocr_scanned_pages)
        parsed = parse_document(path, validated.kind, self.s, render_empty_pages=want_ocr)

        # Start clean so a retry / re-index leaves no stale or duplicate vectors behind.
        self.store.delete_document(owner_id, doc_id)
        self.assets.delete_document(owner_id, doc_id)

        blocks: list[TextBlock] = list(parsed.blocks)
        blocks.extend(self._ocr_pages(parsed.empty_page_renders, warnings))

        image_points, caption_blocks = self._process_images(parsed, owner_id, doc_id, filename, warnings)
        blocks.extend(caption_blocks)
        if image_points:
            self.store.upsert_images(image_points)

        chunks = chunk_blocks(
            blocks,
            size=self.s.chunk_size,
            overlap=self.s.chunk_overlap,
            min_chars=self.s.min_chunk_chars,
        )
        created = datetime.now(UTC).isoformat()
        for batch in _batched(chunks, 32):
            texts = [c.embed_text for c in batch]
            dense = self.text_embedder.embed_documents(texts)
            points = []
            for chunk, vec, text in zip(batch, dense, texts, strict=True):
                idx, val = sparse_document(text)
                payload = {
                    "owner_id": owner_id,
                    "doc_id": doc_id,
                    "filename": filename,
                    "page": chunk.page,
                    "section": chunk.section,
                    "kind": chunk.kind,
                    "chunk_index": chunk.index,
                    "text": chunk.text,
                    "image_id": chunk.image_id,
                    "created_at": created,
                }
                points.append(
                    TextPoint(
                        id=str(uuid.uuid5(_NS, f"{doc_id}:text:{chunk.index}")),
                        dense=vec,
                        sparse_indices=idx,
                        sparse_values=val,
                        payload=payload,
                    )
                )
            self.store.upsert_text(points)

        if not chunks and not image_points:
            warnings.append("No indexable content was found in the document.")
        return IngestResult(len(chunks), len(image_points), parsed.page_count, warnings)

    # ----------------------------------------------------------------------- helpers
    def _ocr_pages(self, renders: dict[int, bytes], warnings: list[str]) -> list[TextBlock]:
        if not renders or not self.vision:
            return []
        out: list[TextBlock] = []
        for page_no, png in sorted(renders.items()):
            try:
                text = self.vision.transcribe(png)
            except UpstreamUnavailable:
                warnings.append("OCR unavailable; scanned pages were skipped.")
                break
            if text:
                out.append(TextBlock(text=text, page=page_no, kind="ocr"))
        return out

    def _process_images(self, parsed, owner_id, doc_id, filename, warnings):
        unique, seen = [], set()
        for img in parsed.images[: self.s.max_images_per_doc]:
            if img.sha256 not in seen:
                seen.add(img.sha256)
                unique.append(img)
        if not unique:
            return [], []

        vectors: list[list[float]] = []
        for batch in _batched(unique, 16):
            vectors.extend(self.image_embedder.embed_images([i.data for i in batch]))

        points: list[ImagePoint] = []
        caption_blocks: list[TextBlock] = []
        captions_done = 0
        vision = self.vision if self.s.caption_images else None
        for img, vec in zip(unique, vectors, strict=True):
            image_id = str(uuid.uuid5(_NS, f"{doc_id}:img:{img.sha256}"))
            ext = "png" if img.mime == "image/png" else "jpg"
            key = self.assets.save(owner_id, doc_id, image_id, ext, img.data)
            caption = None
            if vision and captions_done < self.s.max_captions_per_doc:
                try:
                    caption = vision.caption(img.data)
                    captions_done += 1
                except UpstreamUnavailable:
                    vision = None  # stop trying; images stay searchable via the CLIP vector
                    warnings.append("Image captioning unavailable; images indexed without captions.")
            points.append(
                ImagePoint(
                    id=image_id,
                    dense=vec,
                    payload={
                        "owner_id": owner_id,
                        "doc_id": doc_id,
                        "filename": filename,
                        "page": img.page,
                        "image_id": image_id,
                        "asset_key": key,
                        "mime": img.mime,
                        "width": img.width,
                        "height": img.height,
                        "caption": caption,
                        "kind": "image",
                    },
                )
            )
            if caption:
                caption_blocks.append(
                    TextBlock(text=caption, page=img.page, kind="image_caption", image_id=image_id)
                )
        return points, caption_blocks
