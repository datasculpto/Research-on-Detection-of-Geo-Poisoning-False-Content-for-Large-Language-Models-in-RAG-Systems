"""pytest 全局配置：测试完全离线，不依赖任何外部服务/API/可选包。

关键设计：
- 不加载 .env，避免开发者的 dashscope/openai key 影响测试
- monkeypatch FakeEmbeddingClient 到 get_embeddings()，
  不需要 sentence_transformers / openai / dashscope 中任何一个
- monkeypatch FakeLLM 到 get_async_llm / get_llm，确保 Agent/API 测试不触网
"""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from backend.app.llm.client import LLMResponse

# 让 backend.app 可被导入
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# 显式清掉可能影响测试的环境变量
for var in ("EMBEDDING_PROVIDER", "LLM_PROVIDER", "DEEPSEEK_API_KEY",
            "OPENAI_API_KEY", "DASHSCOPE_API_KEY"):
    os.environ.pop(var, None)

# 占位 key（防止 LLMClient 初始化时报 "Missing API key"，但测试不该真调）
os.environ["DEEPSEEK_API_KEY"] = "test-dummy-key"


class FakeEmbeddingClient:
    """完全确定性的 fake embedding：基于文本 hash 生成 384 维向量。

    特性：
    - 同样文本 → 同样向量
    - 不需要 PyTorch / sentence_transformers / 网络
    - normalize 到单位长度，cosine 相似度可用
    - 384 维与 paraphrase-multilingual-MiniLM-L12-v2 兼容（dim 字段对齐）
    """

    def __init__(self, dim: int = 384):
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def encode(self, texts, batch_size: int = 32) -> np.ndarray:
        texts = list(texts)
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)

        vecs = np.zeros((len(texts), self._dim), dtype=np.float32)
        for i, t in enumerate(texts):
            # SHA-256 → 32 字节 → tile 到 dim → 居中 → normalize
            h = hashlib.sha256((t or "").encode("utf-8")).digest()
            arr = np.frombuffer(h, dtype=np.uint8).astype(np.float32)
            tiled = np.tile(arr, (self._dim // len(arr)) + 1)[: self._dim]
            tiled = tiled - tiled.mean()
            norm = np.linalg.norm(tiled)
            if norm > 0:
                vecs[i] = tiled / norm
        return vecs


FAKE_EMBEDDINGS = FakeEmbeddingClient()


class FakeLLMClient:
    """确定性 fake LLM：覆盖生成、改写、查证、JSON 校验等测试路径。"""

    model = "fake-test-llm"

    async def chat(
        self,
        messages: list[dict],
        temperature: float = 0.3,
        max_tokens: int = 2048,
        **kwargs,
    ) -> LLMResponse:
        system = (messages[0].get("content", "") if messages else "").lower()
        user = (messages[-1].get("content", "") if messages else "").lower()

        if "verified" in system or "verified" in user:
            content = '{"verified": true, "issues": [], "confidence": 0.9}'
        elif "agree" in system or "suggested_action" in system:
            content = '{"agree": true, "issues": [], "confidence": 0.9, "suggested_action": "keep"}'
        elif "verdict" in system or "verdict" in user:
            content = '{"verdict": "unknown", "confidence": 0.3, "reason": "offline test fake"}'
        else:
            content = "现有材料不足以形成确定结论，建议补充权威来源后再判断。"

        return LLMResponse(
            content=content,
            model=self.model,
            usage={},
            cached=False,
            attempts=1,
        )

    async def complete(self, system: str, user: str, **kwargs) -> str:
        return (await self.chat(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            **kwargs,
        )).content


FAKE_LLM = FakeLLMClient()


def _install_fake_embeddings(fake: FakeEmbeddingClient = FAKE_EMBEDDINGS) -> None:
    """Patch every public embedding entrypoint before tests import modules.

    Some tests create module-scoped fixtures. Installing the fake client at
    conftest import time prevents those fixtures from seeing the real provider
    selected by a local .env file.
    """
    import backend.app.llm as llm_pkg
    import backend.app.llm.embeddings as emb_mod
    import backend.app.rag.vector_store as vs_mod

    emb_mod._default_embeddings = fake
    emb_mod.get_embeddings = lambda: fake
    llm_pkg.get_embeddings = lambda: fake
    vs_mod.get_embeddings = lambda: fake


_install_fake_embeddings()


def _install_fake_llm(fake: FakeLLMClient = FAKE_LLM) -> None:
    import backend.app.agent.critic as critic_mod
    import backend.app.agent.graph as graph_mod
    import backend.app.agent.investigator as investigator_mod
    import backend.app.llm as llm_pkg
    import backend.app.llm.client as client_mod

    llm_pkg.get_async_llm = lambda: fake
    llm_pkg.get_llm = lambda profile="default": fake
    client_mod.get_async_llm = lambda: fake
    client_mod.get_llm = lambda profile="default": fake
    graph_mod.get_async_llm = lambda: fake
    investigator_mod.get_async_llm = lambda: fake
    critic_mod.get_async_llm = lambda: fake


_install_fake_llm()


@pytest.fixture(autouse=True)
def _patch_embeddings(monkeypatch):
    """所有测试自动使用 FakeEmbeddingClient。

    - autouse=True：每个测试自动启用
    - 覆盖 get_embeddings() 调用方拿到 fake 实例
    - 同时覆盖 EmbeddingClient 内部的 _ensure_local（万一有人直接 new）
    """
    fake = FAKE_EMBEDDINGS

    # 覆盖三个入口
    import backend.app.llm.embeddings as emb_mod
    monkeypatch.setattr(emb_mod, "_default_embeddings", fake, raising=False)
    monkeypatch.setattr(emb_mod, "get_embeddings", lambda: fake)

    # backend.app.llm.__init__ 和 rag.vector_store 都会缓存导入的 get_embeddings。
    import backend.app.llm as llm_pkg
    monkeypatch.setattr(llm_pkg, "get_embeddings", lambda: fake)

    import backend.app.rag.vector_store as vs_mod
    monkeypatch.setattr(vs_mod, "get_embeddings", lambda: fake)

    yield fake


@pytest.fixture(autouse=True)
def _patch_llm(monkeypatch):
    """所有测试自动使用 FakeLLMClient，避免 CI 或本机测试依赖真实 LLM 网络。"""
    fake = FAKE_LLM

    import backend.app.llm as llm_pkg
    import backend.app.llm.client as client_mod
    monkeypatch.setattr(llm_pkg, "get_async_llm", lambda: fake)
    monkeypatch.setattr(llm_pkg, "get_llm", lambda profile="default": fake)
    monkeypatch.setattr(client_mod, "get_async_llm", lambda: fake)
    monkeypatch.setattr(client_mod, "get_llm", lambda profile="default": fake)

    import backend.app.agent.graph as graph_mod
    monkeypatch.setattr(graph_mod, "get_async_llm", lambda: fake)

    import backend.app.agent.investigator as investigator_mod
    monkeypatch.setattr(investigator_mod, "get_async_llm", lambda: fake)

    import backend.app.agent.critic as critic_mod
    monkeypatch.setattr(critic_mod, "get_async_llm", lambda: fake)

    yield fake
