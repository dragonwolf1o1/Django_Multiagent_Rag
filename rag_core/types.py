"""Plain data containers shared by every layer (no heavy imports here)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Modality = Literal["text", "image"]


@dataclass(slots=True)
class TextBlock:
    text: str
    page: int | None = None
    section: str | None = None
    kind: str = "text"  # text | image_caption | ocr
    image_id: str | None = None


@dataclass(slots=True)
class ImageBlock:
    data: bytes  # normalised JPEG/PNG bytes
    mime: str
    width: int
    height: int
    page: int | None = None
    sha256: str = ""


@dataclass(slots=True)
class ParsedDocument:
    blocks: list[TextBlock]
    images: list[ImageBlock]
    page_count: int | None = None
    # page number -> PNG render of pages that had no extractable text (OCR candidates)
    empty_page_renders: dict[int, bytes] = field(default_factory=dict)


@dataclass(slots=True)
class Chunk:
    text: str
    index: int
    page: int | None = None
    section: str | None = None
    kind: str = "text"
    image_id: str | None = None

    @property
    def embed_text(self) -> str:
        return f"{self.section}\n{self.text}" if self.section else self.text


@dataclass(slots=True)
class TextPoint:
    id: str
    dense: list[float]
    sparse_indices: list[int]
    sparse_values: list[float]
    payload: dict


@dataclass(slots=True)
class ImagePoint:
    id: str
    dense: list[float]
    payload: dict


@dataclass(slots=True)
class Hit:
    id: str
    score: float
    modality: Modality
    doc_id: str
    filename: str
    page: int | None = None
    text: str | None = None
    kind: str = "text"
    section: str | None = None
    image_id: str | None = None
    asset_key: str | None = None  # internal; never expose to clients
    mime: str | None = None
    caption: str | None = None


@dataclass(slots=True)
class RetrievalResult:
    text_hits: list[Hit]
    image_hits: list[Hit]

    @property
    def empty(self) -> bool:
        return not self.text_hits and not self.image_hits


@dataclass(slots=True)
class IngestResult:
    chunks: int
    images: int
    pages: int | None
    warnings: list[str] = field(default_factory=list)
