"""多级缓存管理器。

三层缓存：
- L1 检测结果：key 含文档 content_hash + version，文档变了 hash 变了，自动失效
- L2 Embedding 向量：按 (provider, model, text_hash) 命中
- L3 LLM 调用结果：按 (model, temperature_bucket, prompt_hash) 命中
                   temperature >= 0.5 视为创造性任务，不缓存

命中/未命中计数实时累积，通过 /api/stats/cache 暴露给前端 Dashboard。
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from .redis_client import get_cache_backend


# Key 前缀，方便在 Redis 端按命名空间清理
DETECTION_PREFIX = "geo:det:"
EMBEDDING_PREFIX = "geo:emb:"
LLM_PREFIX = "geo:llm:"
DOC_INDEX_PREFIX = "geo:docidx:"  # doc_id -> [content_hash list]，用于失效

# TTL（秒）
DETECTION_TTL = 86400 * 7        # 7 天
EMBEDDING_TTL = 86400 * 30       # 30 天，embedding 模型不升级就一直能用
LLM_TTL = 86400 * 3              # 3 天
DOC_INDEX_TTL = 86400 * 30


def _sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:16]


def _temp_bucket(temperature: float) -> str:
    """温度桶化：相近温度复用同一份缓存。"""
    if temperature < 0.05:
        return "t00"
    if temperature < 0.25:
        return "t02"
    if temperature < 0.45:
        return "t04"
    return "skip"  # 大于 0.5 的请求不缓存


@dataclass
class CacheStats:
    """命中/未命中计数。layer in {L1, L2, L3}"""
    hits: dict[str, int] = field(default_factory=lambda: {"L1": 0, "L2": 0, "L3": 0})
    misses: dict[str, int] = field(default_factory=lambda: {"L1": 0, "L2": 0, "L3": 0})

    def hit(self, layer: str) -> None:
        self.hits[layer] = self.hits.get(layer, 0) + 1

    def miss(self, layer: str) -> None:
        self.misses[layer] = self.misses.get(layer, 0) + 1

    def hit_rate(self, layer: str) -> float:
        total = self.hits.get(layer, 0) + self.misses.get(layer, 0)
        return self.hits.get(layer, 0) / total if total else 0.0

    def to_dict(self) -> dict:
        return {
            "hits": dict(self.hits),
            "misses": dict(self.misses),
            "hit_rate": {
                "L1_detection": round(self.hit_rate("L1"), 4),
                "L2_embedding": round(self.hit_rate("L2"), 4),
                "L3_llm": round(self.hit_rate("L3"), 4),
            },
        }


class CacheManager:
    """对外门面。所有调用方都通过 manager 而不是直接碰 backend。"""

    def __init__(self):
        self.stats = CacheStats()

    @property
    def backend(self):
        return get_cache_backend()

    @property
    def name(self) -> str:
        return self.backend.name

    # ---------- L1: 检测结果 ----------
    @staticmethod
    def _detection_key(content_hash: str, version: int) -> str:
        return f"{DETECTION_PREFIX}{content_hash}:v{version}"

    async def get_detection(self, content_hash: str, version: int) -> Optional[dict]:
        key = self._detection_key(content_hash, version)
        raw = await self.backend.get(key)
        if raw is None:
            self.stats.miss("L1")
            return None
        self.stats.hit("L1")
        try:
            return json.loads(raw)
        except Exception:
            return None

    async def set_detection(
        self, content_hash: str, version: int, doc_id: str, payload: dict
    ) -> None:
        key = self._detection_key(content_hash, version)
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        await self.backend.set(key, data, ex=DETECTION_TTL)
        # 维护 doc_id -> content_hash 反向索引，便于按 doc_id 失效
        idx_key = f"{DOC_INDEX_PREFIX}{doc_id}"
        await self.backend.set(idx_key, content_hash.encode(), ex=DOC_INDEX_TTL)

    async def invalidate_doc(self, doc_id: str) -> int:
        """文档更新或重建索引时调用，清掉该 doc 的检测缓存。"""
        deleted = await self.backend.scan_delete(f"{DETECTION_PREFIX}*")
        await self.backend.delete(f"{DOC_INDEX_PREFIX}{doc_id}")
        return deleted

    # ---------- L2: Embedding 向量 ----------
    @staticmethod
    def _embedding_key(provider: str, model: str, text: str) -> str:
        return f"{EMBEDDING_PREFIX}{provider}:{model}:{_sha1(text)}"

    async def get_embedding(
        self, provider: str, model: str, text: str
    ) -> Optional[np.ndarray]:
        key = self._embedding_key(provider, model, text)
        raw = await self.backend.get(key)
        if raw is None:
            self.stats.miss("L2")
            return None
        self.stats.hit("L2")
        try:
            return np.frombuffer(raw, dtype=np.float32)
        except Exception:
            return None

    async def set_embedding(
        self, provider: str, model: str, text: str, vector: np.ndarray
    ) -> None:
        key = self._embedding_key(provider, model, text)
        await self.backend.set(
            key, vector.astype(np.float32).tobytes(), ex=EMBEDDING_TTL
        )

    # ---------- L3: LLM 调用结果 ----------
    @staticmethod
    def _llm_key(model: str, temperature: float, messages: list[dict]) -> Optional[str]:
        bucket = _temp_bucket(temperature)
        if bucket == "skip":
            return None
        payload = json.dumps(messages, ensure_ascii=False, sort_keys=True)
        return f"{LLM_PREFIX}{model}:{bucket}:{_sha1(payload)}"

    async def get_llm(
        self, model: str, temperature: float, messages: list[dict]
    ) -> Optional[dict]:
        key = self._llm_key(model, temperature, messages)
        if key is None:
            return None
        raw = await self.backend.get(key)
        if raw is None:
            self.stats.miss("L3")
            return None
        self.stats.hit("L3")
        try:
            return json.loads(raw)
        except Exception:
            return None

    async def set_llm(
        self,
        model: str,
        temperature: float,
        messages: list[dict],
        response: dict,
    ) -> None:
        key = self._llm_key(model, temperature, messages)
        if key is None:
            return
        data = json.dumps(response, ensure_ascii=False).encode("utf-8")
        await self.backend.set(key, data, ex=LLM_TTL)

    # ---------- 维护 ----------
    async def clear_all(self) -> int:
        n = 0
        for p in (DETECTION_PREFIX, EMBEDDING_PREFIX, LLM_PREFIX, DOC_INDEX_PREFIX):
            n += await self.backend.scan_delete(f"{p}*")
        return n

    def snapshot(self) -> dict:
        return {
            "backend": self.name,
            **self.stats.to_dict(),
            "ts": time.time(),
        }


_manager: CacheManager | None = None


def get_cache_manager() -> CacheManager:
    global _manager
    if _manager is None:
        _manager = CacheManager()
    return _manager
