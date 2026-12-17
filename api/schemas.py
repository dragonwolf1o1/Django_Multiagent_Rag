from __future__ import annotations

import re
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator

from rag_core.types import Hit

_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
UUID_PATTERN = r"^[0-9a-fA-F-]{36}$"
MAX_QUESTION = 2000


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class QueryRequest(_Strict):
    question: Annotated[str, Field(min_length=1, max_length=MAX_QUESTION)]
    top_k: Annotated[int, Field(ge=1, le=20)] | None = None
    doc_ids: Annotated[list[str], Field(max_length=50)] | None = None
    include_images: bool = True
    use_vision: bool | None = None  # None => server default

    @field_validator("doc_ids")
    @classmethod
    def _check_ids(cls, v: list[str] | None) -> list[str] | None:
        if v is not None and not all(_ID.match(x) for x in v):
            raise ValueError("doc_ids contains an invalid id")
        return v


class SearchRequest(_Strict):
    query: Annotated[str, Field(min_length=1, max_length=MAX_QUESTION)]
    top_k: Annotated[int, Field(ge=1, le=20)] | None = None
    doc_ids: Annotated[list[str], Field(max_length=50)] | None = None
    include_images: bool = True

    _check_ids = field_validator("doc_ids")(QueryRequest._check_ids.__func__)  # type: ignore[attr-defined]


class SourceOut(BaseModel):
    ref: int
    doc_id: str
    filename: str
    page: int | None = None
    section: str | None = None
    kind: str
    score: float
    snippet: str


class ImageOut(BaseModel):
    ref: str
    image_id: str
    url: str
    doc_id: str
    filename: str
    page: int | None = None
    caption: str | None = None
    score: float


class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceOut]
    images: list[ImageOut]
    model: str
    used_vision: bool
    request_id: str


class SearchResponse(BaseModel):
    sources: list[SourceOut]
    images: list[ImageOut]


class ImageSearchResponse(BaseModel):
    images: list[ImageOut]


class ReadyResponse(BaseModel):
    status: str
    vector_db: bool
    llm: bool


def to_source(hit: Hit, ref: int) -> SourceOut:
    return SourceOut(
        ref=ref,
        doc_id=hit.doc_id,
        filename=hit.filename,
        page=hit.page,
        section=hit.section,
        kind=hit.kind,
        score=round(hit.score, 4),
        snippet=(hit.text or "")[:300],
    )


def to_image(hit: Hit, ref: int) -> ImageOut:
    # asset_key (a filesystem path fragment) is deliberately never exposed.
    return ImageOut(
        ref=f"I{ref}",
        image_id=hit.image_id or hit.id,
        url=f"/v1/images/{hit.image_id or hit.id}",
        doc_id=hit.doc_id,
        filename=hit.filename,
        page=hit.page,
        caption=hit.caption,
        score=round(hit.score, 4),
    )
