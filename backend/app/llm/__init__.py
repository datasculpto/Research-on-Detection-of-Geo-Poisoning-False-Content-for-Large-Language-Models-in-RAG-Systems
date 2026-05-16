"""LLM 抽象层：屏蔽 DeepSeek / OpenAI / Qwen 等差异，对上层提供统一接口。

DeepSeek 故意兼容 OpenAI 协议，所以这里用一套 client 即可。

- get_llm(profile): 同步客户端（detector / pipeline 同步路径）
- get_async_llm(): 异步客户端，配合 LangGraph、批量调用、L3 缓存
- get_embeddings(): embedding 客户端（同步 + encode_with_cache 异步）
"""
from .client import (
    LLMClient,
    AsyncLLMClient,
    LLMResponse,
    get_llm,
    get_async_llm,
    reset_clients,
)
from .embeddings import EmbeddingClient, get_embeddings
from .schemas import VerifyOutput, RewriteOutput

__all__ = [
    "LLMClient",
    "AsyncLLMClient",
    "LLMResponse",
    "get_llm",
    "get_async_llm",
    "reset_clients",
    "EmbeddingClient",
    "get_embeddings",
    "VerifyOutput",
    "RewriteOutput",
]
