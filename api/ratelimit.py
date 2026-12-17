"""Fixed-window per-user rate limiting. Redis when configured (shared across workers)."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Protocol

from fastapi import Depends, HTTPException, Request, status

from api.security import Principal, get_principal

log = logging.getLogger(__name__)


class RateLimiter(Protocol):
    async def hit(self, key: str, limit: int, window_s: int) -> tuple[bool, int]:
        """Return (allowed, retry_after_seconds)."""

    async def close(self) -> None: ...


class MemoryLimiter:
    """Per-process only. Fine for development and single-worker deployments."""

    def __init__(self) -> None:
        self._counts: dict[str, int] = {}
        self._lock = asyncio.Lock()
        self._last_gc = time.monotonic()

    async def hit(self, key: str, limit: int, window_s: int) -> tuple[bool, int]:
        now = time.time()
        window_id = int(now // window_s)
        retry = max(1, int(window_s - (now % window_s)))
        async with self._lock:
            if time.monotonic() - self._last_gc > 300:  # drop stale windows
                self._counts = {k: v for k, v in self._counts.items() if k.rsplit("|", 1)[1] == str(window_id)}
                self._last_gc = time.monotonic()
            full = f"{key}|{window_id}"
            self._counts[full] = self._counts.get(full, 0) + 1
            return self._counts[full] <= limit, retry

    async def close(self) -> None:
        self._counts.clear()


class RedisLimiter:
    def __init__(self, url: str) -> None:
        import redis.asyncio as aioredis

        self._redis = aioredis.from_url(url, socket_timeout=1.0, socket_connect_timeout=1.0)

    async def hit(self, key: str, limit: int, window_s: int) -> tuple[bool, int]:
        now = time.time()
        window_id = int(now // window_s)
        retry = max(1, int(window_s - (now % window_s)))
        full = f"rl:{key}:{window_id}"
        try:
            pipe = self._redis.pipeline()
            pipe.incr(full)
            pipe.expire(full, window_s + 1)
            count, _ = await pipe.execute()
        except Exception as exc:  # noqa: BLE001 - never take the API down because of the limiter
            log.warning("rate limiter unavailable, failing open: %r", exc)
            return True, retry
        return int(count) <= limit, retry

    async def close(self) -> None:
        await self._redis.aclose()


def make_limiter(redis_url: str | None) -> RateLimiter:
    if redis_url:
        return RedisLimiter(redis_url)
    log.warning("API_REDIS_URL not set: rate limits are per-process (not shared across workers).")
    return MemoryLimiter()


def rate_limited(name: str, setting: str):
    """Dependency factory: authenticate, then enforce `setting` requests/minute per user."""

    async def dependency(
        request: Request, principal: Principal = Depends(get_principal)
    ) -> Principal:
        limit = getattr(request.app.state.api_settings, setting)
        allowed, retry = await request.app.state.limiter.hit(f"{name}:{principal.user_id}", limit, 60)
        if not allowed:
            raise HTTPException(
                status.HTTP_429_TOO_MANY_REQUESTS,
                "Rate limit exceeded. Please slow down.",
                headers={"Retry-After": str(retry)},
            )
        return principal

    return dependency
