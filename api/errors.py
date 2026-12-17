"""Exception handlers: useful to clients, silent about internals, never echo user input."""

from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from rag_core.exceptions import ConfigurationError, InvalidDocument, UpstreamUnavailable

log = logging.getLogger("api.errors")


def _rid(request: Request) -> str:
    return getattr(request.state, "request_id", "-")


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(RequestValidationError)
    async def _validation(request: Request, exc: RequestValidationError):
        # Pydantic's default body includes the offending `input` (could be a private query).
        errors = [
            {"loc": list(e.get("loc", ())), "msg": e.get("msg", ""), "type": e.get("type", "")}
            for e in exc.errors()
        ]
        return JSONResponse({"detail": errors, "request_id": _rid(request)}, status_code=422)

    @app.exception_handler(InvalidDocument)
    async def _invalid(request: Request, exc: InvalidDocument):
        return JSONResponse({"detail": str(exc), "request_id": _rid(request)}, status_code=422)

    @app.exception_handler(UpstreamUnavailable)
    async def _upstream(request: Request, exc: UpstreamUnavailable):
        return JSONResponse(
            {"detail": str(exc), "request_id": _rid(request)},
            status_code=503,
            headers={"Retry-After": "5"},
        )

    @app.exception_handler(ConfigurationError)
    async def _config(request: Request, exc: ConfigurationError):
        log.error("configuration error [%s]: %s", _rid(request), exc)
        return JSONResponse({"detail": "Service misconfigured.", "request_id": _rid(request)}, status_code=500)

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception):
        log.exception("unhandled error [%s]", _rid(request))
        return JSONResponse({"detail": "Internal server error.", "request_id": _rid(request)}, status_code=500)
