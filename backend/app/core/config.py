"""配置中心。环境变量优先，dev 默认值兜底。"""
from __future__ import annotations

import os
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    APP_NAME: str = "GEO Poisoning Detector"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False

    # LLM
    LLM_PROVIDER: str = "deepseek"
    LLM_MODEL: str = "deepseek-chat"  # 兼容旧代码 / 默认 profile
    LLM_MODEL_FAST: str = "deepseek-chat"        # 简单任务：rewrite / generate
    LLM_MODEL_STRONG: str = "deepseek-reasoner"  # 关键任务：verify 引用核验
    LLM_MAX_CONCURRENCY: int = 8                 # AsyncLLMClient 信号量上限
    LLM_RETRIES: int = 3                         # 调用失败重试次数
    DEEPSEEK_API_KEY: str = ""
    OPENAI_API_KEY: str = ""
    DASHSCOPE_API_KEY: str = ""

    # Embeddings
    EMBEDDING_PROVIDER: str = "local"
    EMBEDDING_MODEL: str = "paraphrase-multilingual-MiniLM-L12-v2"

    # Cache (Redis)
    REDIS_URL: str = "redis://:1234@127.0.0.1:6379/0"
    CACHE_ENABLED: bool = True

    # MongoDB
    MONGO_URI: str = "mongodb://localhost:27017"
    MONGO_DB: str = "geo_detector"

    # RAG
    RAG_TOP_K: int = 6
    RAG_RISK_THRESHOLD: float = 40.0
    RAG_INDEX_PATH: str = "data/rag_index"
    RAG_CORPUS_PATH: str = "data/labeled/synthetic.jsonl"

    # CORS
    CORS_ORIGINS: list[str] = ["http://localhost:5173", "http://localhost:3000"]


settings = Settings()


def export_to_env() -> None:
    """把配置写回 os.environ，供 LLMClient/EmbeddingClient 读取。"""
    for k in ("LLM_PROVIDER", "LLM_MODEL", "LLM_MODEL_FAST", "LLM_MODEL_STRONG",
              "DEEPSEEK_API_KEY", "OPENAI_API_KEY", "DASHSCOPE_API_KEY",
              "EMBEDDING_PROVIDER", "EMBEDDING_MODEL", "REDIS_URL"):
        v = getattr(settings, k, "")
        if v:
            os.environ.setdefault(k, str(v))


export_to_env()
