from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, HTTPException, Path, Request, Response

from api.ratelimit import rate_limited
from api.schemas import UUID_PATTERN
from api.security import Principal
from rag_core.exceptions import InvalidDocument

router = APIRouter(prefix="/v1", tags=["images"])

_limit = rate_limited("search", "rate_limit_search_per_min")
_SERVABLE = {"image/jpeg", "image/png"}


@router.get("/images/{image_id}", response_class=Response)
async def get_image(
    request: Request,
    image_id: str = Path(pattern=UUID_PATTERN),
    principal: Principal = Depends(_limit),
):
    """Serve an extracted image, only to the user who owns the document it came from."""
    svc = request.app.state.service
    hit = await svc.aget_image_hit(image_id, principal.user_id)
    if hit is None or not hit.asset_key:
        raise HTTPException(404, "Image not found.")  # identical for "missing" and "not yours"
    try:
        data = await asyncio.to_thread(svc.assets.read, hit.asset_key)
    except (OSError, InvalidDocument):
        raise HTTPException(404, "Image not found.") from None
    mime = hit.mime if hit.mime in _SERVABLE else "application/octet-stream"
    return Response(
        content=data,
        media_type=mime,
        headers={"Cache-Control": "private, max-age=3600", "Content-Disposition": "inline"},
    )
