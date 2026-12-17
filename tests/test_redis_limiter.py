"""Exercise the shared (Redis) rate limiter against a real redis-server. Skipped if unavailable."""

from __future__ import annotations

import asyncio
import shutil
import socket
import subprocess
import time

import pytest

from api.ratelimit import RedisLimiter

pytestmark = pytest.mark.skipif(shutil.which("redis-server") is None, reason="redis-server not installed")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def redis_url(tmp_path):
    port = free_port()
    proc = subprocess.Popen(  # noqa: S603
        ["redis-server", "--port", str(port), "--bind", "127.0.0.1", "--save", "", "--appendonly", "no",
         "--dir", str(tmp_path)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    for _ in range(50):
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
            break
        except OSError:
            time.sleep(0.1)
    yield f"redis://127.0.0.1:{port}/0"
    proc.terminate()
    proc.wait(timeout=5)


def test_limit_is_enforced_and_shared_between_instances(redis_url):
    async def run():
        a, b = RedisLimiter(redis_url), RedisLimiter(redis_url)  # two "workers"
        results = [(await (a if i % 2 else b).hit("query:7", 3, 60))[0] for i in range(5)]
        other_user = (await a.hit("query:8", 3, 60))[0]
        _, retry = await a.hit("query:7", 3, 60)
        await a.close()
        await b.close()
        return results, other_user, retry

    results, other_user, retry = asyncio.run(run())
    assert results == [True, True, True, False, False]  # shared counter across instances
    assert other_user is True and 1 <= retry <= 60


def test_fails_open_when_redis_is_down():
    async def run():
        limiter = RedisLimiter(f"redis://127.0.0.1:{free_port()}/0")  # nothing listening
        allowed, _ = await limiter.hit("query:1", 1, 60)
        await limiter.close()
        return allowed

    assert asyncio.run(run()) is True  # an outage of the limiter must not take the API down
