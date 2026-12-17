"""Minimal Ollama client (sync for workers, async + streaming for the API)."""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from typing import Any

import httpx

from rag_core.config import Settings
from rag_core.exceptions import UpstreamUnavailable

log = logging.getLogger(__name__)


class OllamaClient:
    def __init__(self, s: Settings):
        self._base = s.ollama_url.rstrip("/")
        self._timeout = httpx.Timeout(s.llm_timeout_s, connect=5.0)
        self._options = {"temperature": s.llm_temperature, "num_ctx": s.llm_num_ctx}
        self._keep_alive = s.llm_keep_alive
        self._sync: httpx.Client | None = None
        self._async: httpx.AsyncClient | None = None

    # -------------------------------------------------------------------- helpers
    def _payload(self, model: str, messages: list[dict[str, Any]], stream: bool) -> dict[str, Any]:
        return {
            "model": model,
            "messages": messages,
            "stream": stream,
            "options": self._options,
            "keep_alive": self._keep_alive,
        }

    @staticmethod
    def _fail(exc: Exception) -> UpstreamUnavailable:
        log.warning("ollama request failed: %r", exc)
        if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code == 404:
            return UpstreamUnavailable("The configured language model is not installed.")
        return UpstreamUnavailable("The language model service is unavailable.")

    # ----------------------------------------------------------------------- sync
    def chat_sync(self, model: str, messages: list[dict[str, Any]]) -> str:
        if self._sync is None:
            self._sync = httpx.Client(base_url=self._base, timeout=self._timeout)
        try:
            r = self._sync.post("/api/chat", json=self._payload(model, messages, False))
            r.raise_for_status()
            return r.json()["message"]["content"]
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            raise self._fail(exc) from exc

    def ping_sync(self) -> bool:
        try:
            return httpx.get(f"{self._base}/api/tags", timeout=2.0).status_code == 200
        except httpx.HTTPError:
            return False

    # ---------------------------------------------------------------------- async
    def _aclient(self) -> httpx.AsyncClient:
        if self._async is None:
            self._async = httpx.AsyncClient(base_url=self._base, timeout=self._timeout)
        return self._async

    async def chat(self, model: str, messages: list[dict[str, Any]]) -> str:
        try:
            r = await self._aclient().post("/api/chat", json=self._payload(model, messages, False))
            r.raise_for_status()
            return r.json()["message"]["content"]
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            raise self._fail(exc) from exc

    async def chat_stream(self, model: str, messages: list[dict[str, Any]]) -> AsyncIterator[str]:
        try:
            async with self._aclient().stream(
                "POST", "/api/chat", json=self._payload(model, messages, True)
            ) as r:
                if r.status_code >= 400:
                    await r.aread()
                    r.raise_for_status()
                async for line in r.aiter_lines():
                    if not line:
                        continue
                    data = json.loads(line)
                    if data.get("error"):
                        raise UpstreamUnavailable("The language model reported an error.")
                    chunk = (data.get("message") or {}).get("content", "")
                    if chunk:
                        yield chunk
                    if data.get("done"):
                        break
        except (httpx.HTTPError, ValueError) as exc:
            raise self._fail(exc) from exc

    async def aping(self) -> bool:
        try:
            r = await self._aclient().get("/api/tags", timeout=2.0)
            return r.status_code == 200
        except httpx.HTTPError:
            return False

    async def aclose(self) -> None:
        if self._async is not None:
            await self._async.aclose()
            self._async = None
        if self._sync is not None:
            self._sync.close()
            self._sync = None
