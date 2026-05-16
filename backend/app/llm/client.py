"""统一 LLM 客户端。

新增能力：
- 多模型 profile（fast / strong / default），同一家 provider 内只切 model 名
- AsyncLLMClient：基于 AsyncOpenAI，配合信号量做并发限流
- L3 缓存：低温调用结果按 (model, temperature_bucket, messages_hash) 复用
- 智能重试：
  * 区分错误类型——4xx 参数错误立即抛、429/5xx/网络超时才重试
  * 指数退避 + 随机抖动，避免雷击效应
  * 同步和异步两套实现共享同一套退避策略

DeepSeek 故意兼容 OpenAI 协议，所以这里用一套 client 即可。
"""
from __future__ import annotations

import asyncio
import os
import random
import time
from dataclasses import dataclass
from typing import Awaitable, Callable, Iterable, Literal

from openai import OpenAI, AsyncOpenAI
from openai import APIConnectionError, APITimeoutError, RateLimitError, APIStatusError


Profile = Literal["fast", "strong", "default"]


PROVIDER_DEFAULTS = {
    "deepseek": {
        "base_url": "https://api.deepseek.com/v1",
        "env_key": "DEEPSEEK_API_KEY",
        "default_model": "deepseek-chat",
    },
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "env_key": "OPENAI_API_KEY",
        "default_model": "gpt-4o-mini",
    },
    "qwen": {
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "env_key": "DASHSCOPE_API_KEY",
        "default_model": "qwen-plus",
    },
}


@dataclass
class LLMResponse:
    content: str
    model: str
    usage: dict
    cached: bool = False
    attempts: int = 1


def _should_retry(err: Exception) -> bool:
    """区分错误类型：5xx/429/网络重试，4xx 直接抛。"""
    if isinstance(err, (APIConnectionError, APITimeoutError, RateLimitError)):
        return True
    if isinstance(err, APIStatusError):
        status = getattr(err, "status_code", None)
        if status is None:
            return False
        # 5xx 服务端问题、408 超时、429 限流 → 重试
        return status >= 500 or status in (408, 429)
    # 其余异常（包含 client-side ValueError 等）保险起见也重试一次
    return True


def _backoff_sleep_seconds(attempt: int) -> float:
    """指数退避 + 30% 抖动。attempt 从 0 起。"""
    base = min(8.0, 0.5 * (2 ** attempt))
    return base * (1 + random.uniform(-0.3, 0.3))


class _BaseLLMClient:
    """两套 client 的共用配置。"""

    def __init__(
        self,
        provider: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        model_fast: str | None = None,
        model_strong: str | None = None,
        base_url: str | None = None,
        timeout: float = 60.0,
    ):
        provider = provider or os.environ.get("LLM_PROVIDER", "deepseek")
        if provider not in PROVIDER_DEFAULTS:
            raise ValueError(f"Unknown LLM provider: {provider}")
        cfg = PROVIDER_DEFAULTS[provider]
        self.provider = provider
        self.model_default = model or os.environ.get("LLM_MODEL") or cfg["default_model"]
        self.model_fast = (
            model_fast or os.environ.get("LLM_MODEL_FAST") or self.model_default
        )
        self.model_strong = (
            model_strong or os.environ.get("LLM_MODEL_STRONG") or self.model_default
        )
        self.api_key = api_key or os.environ.get(cfg["env_key"]) or ""
        self.base_url = base_url or cfg["base_url"]
        self.timeout = timeout
        if not self.api_key:
            raise RuntimeError(
                f"Missing API key. Set {cfg['env_key']} or pass api_key explicitly."
            )

    def model_for(self, profile: Profile = "default") -> str:
        if profile == "fast":
            return self.model_fast
        if profile == "strong":
            return self.model_strong
        return self.model_default


class LLMClient(_BaseLLMClient):
    """同步客户端。兼容老代码（detector / pipeline 同步路径）。"""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.client = OpenAI(
            api_key=self.api_key, base_url=self.base_url, timeout=self.timeout
        )

    @property
    def model(self) -> str:  # 兼容旧字段
        return self.model_default

    def chat(
        self,
        messages: list[dict],
        temperature: float = 0.3,
        max_tokens: int = 2048,
        retries: int | None = None,
        profile: Profile = "default",
        **kwargs,
    ) -> LLMResponse:
        retries = retries if retries is not None else int(os.environ.get("LLM_RETRIES", 3))
        model = self.model_for(profile)
        last_err: Exception | None = None
        for attempt in range(retries + 1):
            try:
                resp = self.client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    **kwargs,
                )
                choice = resp.choices[0]
                usage = resp.usage.model_dump() if resp.usage else {}
                return LLMResponse(
                    content=choice.message.content or "",
                    model=resp.model,
                    usage=usage,
                    attempts=attempt + 1,
                )
            except Exception as e:
                last_err = e
                if attempt >= retries or not _should_retry(e):
                    break
                time.sleep(_backoff_sleep_seconds(attempt))
        raise RuntimeError(f"LLM call failed after retries: {last_err}")

    def complete(self, system: str, user: str, **kwargs) -> str:
        resp = self.chat(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            **kwargs,
        )
        return resp.content


class AsyncLLMClient(_BaseLLMClient):
    """异步客户端。给 LangGraph 异步节点、批量 LLM 调用使用。

    - 支持 L3 缓存：低温调用结果按 (model, temperature_bucket, messages_hash) 复用
    - 支持信号量限流，避免并发把 provider 打挂
    """

    def __init__(self, max_concurrency: int = 8, **kwargs):
        super().__init__(**kwargs)
        self.client = AsyncOpenAI(
            api_key=self.api_key, base_url=self.base_url, timeout=self.timeout
        )
        self._sem = asyncio.Semaphore(max_concurrency)

    async def chat(
        self,
        messages: list[dict],
        temperature: float = 0.3,
        max_tokens: int = 2048,
        retries: int | None = None,
        profile: Profile = "default",
        cache=None,  # CacheManager | None
        **kwargs,
    ) -> LLMResponse:
        retries = retries if retries is not None else int(os.environ.get("LLM_RETRIES", 3))
        model = self.model_for(profile)

        # L3 缓存查
        if cache is not None:
            cached = await cache.get_llm(model, temperature, messages)
            if cached is not None:
                return LLMResponse(
                    content=cached.get("content", ""),
                    model=cached.get("model", model),
                    usage=cached.get("usage", {}),
                    cached=True,
                    attempts=0,
                )

        last_err: Exception | None = None
        for attempt in range(retries + 1):
            try:
                async with self._sem:
                    resp = await self.client.chat.completions.create(
                        model=model,
                        messages=messages,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        **kwargs,
                    )
                choice = resp.choices[0]
                usage = resp.usage.model_dump() if resp.usage else {}
                response = LLMResponse(
                    content=choice.message.content or "",
                    model=resp.model,
                    usage=usage,
                    attempts=attempt + 1,
                )
                # 写回 L3
                if cache is not None:
                    await cache.set_llm(
                        model, temperature, messages,
                        {"content": response.content, "model": response.model, "usage": usage},
                    )
                return response
            except Exception as e:
                last_err = e
                if attempt >= retries or not _should_retry(e):
                    break
                await asyncio.sleep(_backoff_sleep_seconds(attempt))
        raise RuntimeError(f"LLM call failed after retries: {last_err}")

    async def complete(self, system: str, user: str, **kwargs) -> str:
        resp = await self.chat(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            **kwargs,
        )
        return resp.content

    async def gather_chats(
        self,
        requests: list[dict],
        cache=None,
        profile: Profile = "default",
    ) -> list[LLMResponse]:
        """批量并发调用。requests 每条形如 {messages, temperature, max_tokens, ...}"""
        async def _one(req: dict) -> LLMResponse:
            return await self.chat(
                req["messages"],
                temperature=req.get("temperature", 0.3),
                max_tokens=req.get("max_tokens", 2048),
                profile=req.get("profile", profile),
                cache=cache,
            )
        return await asyncio.gather(*[_one(r) for r in requests])


_default_client: LLMClient | None = None
_async_client: AsyncLLMClient | None = None


def get_llm(profile: Profile = "default") -> LLMClient:
    """同步客户端（兼容旧代码）。
    profile 仅决定后续 .chat(...) 时默认 model；底层 client 单例共用。"""
    global _default_client
    if _default_client is None:
        _default_client = LLMClient()
    # profile 不影响 client 本身，只在调用时按 profile 选 model
    # 这里保留参数主要是为了让调用方语义更清晰
    _default_client._next_profile = profile  # type: ignore[attr-defined]
    return _default_client


def get_async_llm() -> AsyncLLMClient:
    global _async_client
    if _async_client is None:
        max_concurrency = int(os.environ.get("LLM_MAX_CONCURRENCY", 8))
        _async_client = AsyncLLMClient(max_concurrency=max_concurrency)
    return _async_client


def reset_clients() -> None:
    """测试 / 切换配置时用。"""
    global _default_client, _async_client
    _default_client = None
    _async_client = None
