"""FastAPI application factory.

Run:  uvicorn api.main:app --host 127.0.0.1 --port 8001 --proxy-headers
Models load once per worker at startup, so size `--workers` to your RAM/VRAM, not your cores.
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware

from api.errors import install_error_handlers
from api.middleware import BodySizeLimitMiddleware, SecurityHeadersMiddleware
from api.ratelimit import make_limiter
from api.routers import health, images, query, search
from api.settings import ApiSettings, get_api_settings
from rag_core import __version__
from rag_core.service import RAGService

log = logging.getLogger("api")


def create_app(settings: ApiSettings | None = None, service: RAGService | None = None) -> FastAPI:
    cfg = settings or get_api_settings()
    cfg.validate_runtime()
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        owns_service = service is None
        svc = service or await asyncio.to_thread(RAGService.from_settings)  # loads models
        app.state.service = svc
        # Warm the embedder so the first real request doesn't pay the cold-start cost.
        await asyncio.to_thread(svc.retriever.text_embedder.embed_query, "warm-up")
        log.info("rag service ready (v%s)", __version__)
        try:
            yield
        finally:
            await app.state.limiter.close()
            if owns_service:
                await svc.aclose()

    app = FastAPI(
        title="Private Multimodal RAG API",
        version=__version__,
        lifespan=lifespan,
        docs_url="/docs" if cfg.docs_enabled else None,
        redoc_url=None,
        openapi_url="/openapi.json" if cfg.docs_enabled else None,
    )
    app.state.api_settings = cfg
    app.state.limiter = make_limiter(cfg.redis_url)

    # Starlette runs the LAST added middleware first (outermost).
    app.add_middleware(BodySizeLimitMiddleware, max_bytes=cfg.max_body_bytes)
    if cfg.cors_origin_list:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=cfg.cors_origin_list,
            allow_methods=["GET", "POST"],
            allow_headers=["Authorization", "Content-Type"],
            allow_credentials=False,  # bearer tokens, never cookies
            max_age=600,
        )
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=cfg.allowed_host_list)
    app.add_middleware(
        SecurityHeadersMiddleware,
        hsts=cfg.hsts and cfg.env == "production",
        csp=not cfg.docs_enabled,
    )

    install_error_handlers(app)
    for module in (health, query, search, images):
        app.include_router(module.router)
    return app


def __getattr__(name: str):
    # `uvicorn api.main:app` builds the app lazily so importing this module stays side-effect free.
    if name == "app":
        global app  # noqa: PLW0603
        app = create_app()
        return app
    raise AttributeError(name)
