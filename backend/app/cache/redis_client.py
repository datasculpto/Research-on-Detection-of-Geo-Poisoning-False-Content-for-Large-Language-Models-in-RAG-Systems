"""Redis 异步客户端 + 内存兜底实现。

设计要点：
- 用 redis.asyncio，所有读写都是 awaitable，配合 FastAPI 的 async 路由零阻塞。
- 启动时 init_cache() 主动 ping，失败则 _use_memory = True，整个进程改走内存。
- 内存实现是简化版 LRU + 过期时间：每次 get 时检查 TTL，过期立即删除。
- 这样上层代码只面对 CacheBackend 一个抽象，不需要 if redis else memory 散落各处。
"""
from __future__ import annotations

import asyncio
import time
from collections import OrderedDict
from typing import Any, Optional

from ..core import settings

try:
    import redis.asyncio as aioredis  # type: ignore
    _HAS_REDIS = True
except Exception:  # pragma: no cover
    _HAS_REDIS = False


class CacheBackend:
    """统一抽象：bytes/str in, bytes out。"""

    name: str = "noop"

    async def get(self, key: str) -> Optional[bytes]:
        return None

    async def set(self, key: str, value: bytes, ex: int | None = None) -> None:
        return None

    async def delete(self, key: str) -> None:
        return None

    async def scan_delete(self, pattern: str) -> int:
        return 0

    async def ping(self) -> bool:
        return True


class MemoryBackend(CacheBackend):
    """LRU + TTL 的内存实现。"""

    name = "memory"

    def __init__(self, max_items: int = 50000):
        self._store: OrderedDict[str, tuple[bytes, float | None]] = OrderedDict()
        self._max = max_items
        self._lock = asyncio.Lock()

    async def get(self, key: str) -> Optional[bytes]:
        async with self._lock:
            item = self._store.get(key)
            if item is None:
                return None
            value, expire_at = item
            if expire_at is not None and expire_at < time.time():
                self._store.pop(key, None)
                return None
            self._store.move_to_end(key)
            return value

    async def set(self, key: str, value: bytes, ex: int | None = None) -> None:
        async with self._lock:
            expire_at = (time.time() + ex) if ex else None
            self._store[key] = (value, expire_at)
            self._store.move_to_end(key)
            while len(self._store) > self._max:
                self._store.popitem(last=False)

    async def delete(self, key: str) -> None:
        async with self._lock:
            self._store.pop(key, None)

    async def scan_delete(self, pattern: str) -> int:
        prefix = pattern.rstrip("*")
        async with self._lock:
            keys = [k for k in self._store if k.startswith(prefix)]
            for k in keys:
                self._store.pop(k, None)
            return len(keys)

    async def ping(self) -> bool:
        return True


class RedisBackend(CacheBackend):
    name = "redis"

    def __init__(self, client):
        self._client = client

    async def get(self, key: str) -> Optional[bytes]:
        return await self._client.get(key)

    async def set(self, key: str, value: bytes, ex: int | None = None) -> None:
        await self._client.set(key, value, ex=ex)

    async def delete(self, key: str) -> None:
        await self._client.delete(key)

    async def scan_delete(self, pattern: str) -> int:
        deleted = 0
        async for k in self._client.scan_iter(match=pattern, count=200):
            await self._client.delete(k)
            deleted += 1
        return deleted

    async def ping(self) -> bool:
        try:
            await self._client.ping()
            return True
        except Exception:
            return False

    async def close(self) -> None:
        try:
            await self._client.aclose()
        except Exception:
            pass


_backend: CacheBackend = CacheBackend()


async def init_cache() -> CacheBackend:
    """启动入口：尝试 Redis，失败降级内存。"""
    global _backend
    if not _HAS_REDIS:
        print("[cache] redis library not installed; falling back to memory backend")
        _backend = MemoryBackend()
        return _backend

    try:
        client = aioredis.from_url(
            settings.REDIS_URL,
            decode_responses=False,
            socket_connect_timeout=1.5,
            socket_timeout=1.5,
        )
        await client.ping()
        _backend = RedisBackend(client)
        print(f"[cache] redis connected: {settings.REDIS_URL}")
    except Exception as e:
        print(f"[cache] redis unavailable, fallback to memory: {e}")
        _backend = MemoryBackend()
    return _backend


async def close_cache() -> None:
    global _backend
    if isinstance(_backend, RedisBackend):
        await _backend.close()
    _backend = CacheBackend()


def get_cache_backend() -> CacheBackend:
    return _backend
