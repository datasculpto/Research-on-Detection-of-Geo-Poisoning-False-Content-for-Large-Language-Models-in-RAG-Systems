"""缓存层。

提供多级缓存（检测结果 / Embedding / LLM 调用）与一致性管理。

- 默认连接本地 Redis（127.0.0.1:6379）。
- Redis 不可用时自动降级为本进程内存（LRU + TTL），保证演示不中断。
- 所有 key 统一带前缀 geo:，便于在 Redis 端按命名空间清理。
"""
from .redis_client import init_cache, close_cache, get_cache_backend
from .manager import CacheManager, get_cache_manager

__all__ = [
    "init_cache",
    "close_cache",
    "get_cache_backend",
    "CacheManager",
    "get_cache_manager",
]
