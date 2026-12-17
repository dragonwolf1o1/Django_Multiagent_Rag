from __future__ import annotations

from fastapi import APIRouter, Depends, File, Request, UploadFile

from api.ratelimit import rate_limited
from api.schemas import (
    ImageSearchResponse,
    SearchRequest,
    SearchResponse,
    to_image,
    to_source,
)
from api.security import Principal
from rag_core.exceptions import InvalidDocument
from rag_core.security.files import validate_image_bytes

router = APIRouter(prefix="/v1/search", tags=["search"])

_limit = rate_limited("search", "rate_limit_search_per_min")


@router.post("", response_model=SearchResponse)
async def search_text(body: SearchRequest, request: Request, principal: Principal = Depends(_limit)):
    """Retrieval only (no LLM): the passages and images that would ground an answer."""
    result = await request.app.state.service.asearch(
        body.query,
        principal.user_id,
        top_k=body.top_k,
        doc_ids=body.doc_ids,
        include_images=body.include_images,
    )
    return SearchResponse(
        sources=[to_source(h, i) for i, h in enumerate(result.text_hits, 1)],
        images=[to_image(h, j) for j, h in enumerate(result.image_hits, 1)],
    )


@router.post("/image", response_model=ImageSearchResponse)
async def search_by_image(
    request: Request,
    file: UploadFile = File(...),
    principal: Principal = Depends(_limit),
):
    """Find the caller's images that look like the uploaded one (image -> image)."""
    svc = request.app.state.service
    limit = request.app.state.api_settings.max_body_bytes
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise InvalidDocument("The image is too large.")
    validate_image_bytes(data, max_bytes=limit, max_image_pixels=svc.s.max_image_pixels)
    hits = await svc.asearch_by_image(data, principal.user_id, top_k=5)
    return ImageSearchResponse(images=[to_image(h, j) for j, h in enumerate(hits, 1)])
