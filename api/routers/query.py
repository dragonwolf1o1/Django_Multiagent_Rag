from __future__ import annotations

import json
import logging
import time

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse

from api.ratelimit import rate_limited
from api.schemas import QueryRequest, QueryResponse, to_image, to_source
from api.security import Principal
from rag_core.exceptions import UpstreamUnavailable
from rag_core.service import PreparedQuery

log = logging.getLogger("api.query")
router = APIRouter(prefix="/v1", tags=["rag"])

_limit = rate_limited("query", "rate_limit_query_per_min")


def _citations(prepared: PreparedQuery) -> tuple[list, list]:
    sources = [to_source(h, i) for i, h in enumerate(prepared.result.text_hits, 1)]
    images = [to_image(h, j) for j, h in enumerate(prepared.result.image_hits, 1)]
    return sources, images


def _prepare(request: Request, body: QueryRequest, principal: Principal):
    return request.app.state.service.aprepare(
        body.question,
        principal.user_id,
        top_k=body.top_k,
        doc_ids=body.doc_ids,
        include_images=body.include_images,
        use_vision=body.use_vision,
    )


@router.post("/query", response_model=QueryResponse)
async def query(body: QueryRequest, request: Request, principal: Principal = Depends(_limit)):
    """Retrieve from the caller's documents and answer with citations."""
    started = time.perf_counter()
    svc = request.app.state.service
    prepared = await _prepare(request, body, principal)
    answer = await svc.agenerate(prepared)
    sources, images = _citations(prepared)
    log.info(  # privacy: never log the question or the answer
        "query user=%s sources=%d images=%d vision=%s ms=%d",
        principal.user_id, len(sources), len(images), prepared.used_vision,
        (time.perf_counter() - started) * 1000,
    )
    return QueryResponse(
        answer=answer,
        sources=sources,
        images=images,
        model=prepared.model,
        used_vision=prepared.used_vision,
        request_id=request.state.request_id,
    )


def _sse(event: str, data: dict) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode()


@router.post("/query/stream")
async def query_stream(body: QueryRequest, request: Request, principal: Principal = Depends(_limit)):
    """Server-Sent Events: `sources` first, then `token` events, then `done` (or `error`)."""
    svc = request.app.state.service
    prepared = await _prepare(request, body, principal)  # failures here are normal HTTP errors
    sources, images = _citations(prepared)

    async def events():
        yield _sse(
            "sources",
            {
                "sources": [s.model_dump() for s in sources],
                "images": [i.model_dump() for i in images],
                "model": prepared.model,
                "used_vision": prepared.used_vision,
                "request_id": request.state.request_id,
            },
        )
        try:
            async for token in svc.agenerate_stream(prepared):
                yield _sse("token", {"t": token})
            yield _sse("done", {})
        except UpstreamUnavailable as exc:
            yield _sse("error", {"message": str(exc)})
        except Exception:  # noqa: BLE001 - headers already sent; report generically
            log.exception("stream failed")
            yield _sse("error", {"message": "Internal server error."})

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )
