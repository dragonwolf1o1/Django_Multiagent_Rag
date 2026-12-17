from __future__ import annotations

from fastapi import APIRouter, Request, Response, status

from api.schemas import ReadyResponse

router = APIRouter(tags=["health"])


@router.get("/healthz", include_in_schema=False)
async def liveness() -> dict[str, str]:
    """Process is up. No dependency checks (so orchestrators don't restart-loop on Qdrant)."""
    return {"status": "ok"}


@router.get("/readyz", response_model=ReadyResponse)
async def readiness(request: Request, response: Response) -> ReadyResponse:
    """Dependencies reachable. Booleans only; no hostnames or versions leak."""
    state = await request.app.state.service.ahealth()
    ok = all(state.values())
    if not ok:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return ReadyResponse(status="ready" if ok else "degraded", **state)
