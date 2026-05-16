"""向量化抽象。

支持三种 provider，由环境变量 EMBEDDING_PROVIDER 切换：

- local (默认): sentence-transformers 本地模型，需要 PyTorch
- dashscope: 通义千问 text-embedding-v3 (1024 维)，OpenAI 兼容，免费额度足够
- openai: OpenAI text-embedding-3-small (1536 维)

DashScope 单次最多 10 条 input，需要分批；接口走兼容模式，沿用 openai SDK。
"""
from __future__ import annotations

import os
from typing import Sequence

import numpy as np


PROVIDER_DEFAULTS = {
    "local": {
        "default_model": "paraphrase-multilingual-MiniLM-L12-v2",
        "dim": 384,
    },
    "dashscope": {
        "default_model": "text-embedding-v3",
        "dim": 1024,
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "env_key": "DASHSCOPE_API_KEY",
        "max_batch": 10,
    },
    "openai": {
        "default_model": "text-embedding-3-small",
        "dim": 1536,
        "base_url": "https://api.openai.com/v1",
        "env_key": "OPENAI_API_KEY",
        "max_batch": 100,
    },
}


class EmbeddingClient:
    def __init__(self, provider: str | None = None, model_name: str | None = None):
        self._provider = provider or os.environ.get("EMBEDDING_PROVIDER", "local")
        if self._provider not in PROVIDER_DEFAULTS:
            raise ValueError(f"Unknown embedding provider: {self._provider}")
        cfg = PROVIDER_DEFAULTS[self._provider]
        self.model_name = (
            model_name
            or os.environ.get("EMBEDDING_MODEL")
            or cfg["default_model"]
        )
        self._model = None
        self._api_client = None

    def _ensure_local(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)

    def _ensure_api(self):
        if self._api_client is None:
            from openai import OpenAI
            cfg = PROVIDER_DEFAULTS[self._provider]
            api_key = os.environ.get(cfg["env_key"], "")
            if not api_key:
                raise RuntimeError(
                    f"Missing {cfg['env_key']} for embedding provider {self._provider}"
                )
            self._api_client = OpenAI(api_key=api_key, base_url=cfg["base_url"])

    def encode(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        texts = list(texts)
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)

        if self._provider == "local":
            self._ensure_local()
            return np.asarray(
                self._model.encode(
                    texts,
                    batch_size=batch_size,
                    show_progress_bar=False,
                    normalize_embeddings=True,
                ),
                dtype=np.float32,
            )

        # API providers
        self._ensure_api()
        cfg = PROVIDER_DEFAULTS[self._provider]
        max_batch = min(batch_size, cfg["max_batch"])
        vectors: list[list[float]] = []
        for i in range(0, len(texts), max_batch):
            chunk = texts[i : i + max_batch]
            resp = self._api_client.embeddings.create(
                model=self.model_name,
                input=chunk,
                encoding_format="float",
            )
            vectors.extend(d.embedding for d in resp.data)

        arr = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)
        return arr / norms

    async def encode_with_cache(
        self,
        texts: Sequence[str],
        cache=None,  # CacheManager | None
        batch_size: int = 32,
    ) -> np.ndarray:
        """带 L2 缓存的异步 encode。

        - 命中：直接返回 numpy 向量
        - 未命中：分批调用底层 encode(同步)，写回缓存
        - 顺序对齐：返回数组的 shape[0] = len(texts)，且与输入顺序一致

        本地模型推理本质同步且较快，这里 await 主要是为了缓存 I/O。
        """
        texts = list(texts)
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)

        if cache is None:
            return self.encode(texts, batch_size=batch_size)

        # 并发查 L2
        import asyncio

        cached: list[np.ndarray | None] = [None] * len(texts)

        async def _probe(i: int, t: str):
            v = await cache.get_embedding(self._provider, self.model_name, t)
            if v is not None and len(v) == self.dim:
                cached[i] = v

        await asyncio.gather(*[_probe(i, t) for i, t in enumerate(texts)])

        miss_indices = [i for i, v in enumerate(cached) if v is None]
        if miss_indices:
            miss_texts = [texts[i] for i in miss_indices]
            new_vecs = self.encode(miss_texts, batch_size=batch_size)
            for j, i in enumerate(miss_indices):
                cached[i] = new_vecs[j]
            # 写回
            await asyncio.gather(
                *[
                    cache.set_embedding(
                        self._provider, self.model_name, texts[i], cached[i]
                    )
                    for i in miss_indices
                ]
            )

        return np.stack(cached, axis=0).astype(np.float32)

    @property
    def dim(self) -> int:
        if self._provider == "local":
            self._ensure_local()
            return self._model.get_sentence_embedding_dimension()
        return PROVIDER_DEFAULTS[self._provider]["dim"]


_default_embeddings: EmbeddingClient | None = None


def get_embeddings() -> EmbeddingClient:
    global _default_embeddings
    if _default_embeddings is None:
        _default_embeddings = EmbeddingClient()
    return _default_embeddings


def reset_embeddings():
    """供测试/切换 provider 时用。"""
    global _default_embeddings
    _default_embeddings = None
