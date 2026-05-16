"""FastAPI 应用入口。"""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .api import detect, rag, agent, stats
from .cache import init_cache, close_cache, get_cache_manager
from .core import settings
from .db import mongo

# 启动时构建好的向量库（在 lifespan 里挂到 app.state）
from .detector.io import read_documents
from .rag import FaissStore


@asynccontextmanager
async def lifespan(app: FastAPI):
    await mongo.init_db()
    backend = await init_cache()
    app.state.cache = get_cache_manager()
    print(f"[cache] manager ready (backend={backend.name})")

    corpus_path = Path(settings.RAG_CORPUS_PATH)
    index_path = Path(settings.RAG_INDEX_PATH)
    store: FaissStore | None = None

    if index_path.exists() and (index_path / "index.faiss").exists():
        try:
            store = FaissStore.load(index_path)
            print(f"[rag] loaded pre-built index: {len(store)} docs")
        except Exception as e:
            print(f"[rag] load index failed, will rebuild: {e}")
            store = None

    if store is None and corpus_path.exists():
        print(f"[rag] building index from {corpus_path} ...")
        docs = read_documents(corpus_path)
        store = FaissStore()
        store.add(docs)
        try:
            store.save(index_path)
            print(f"[rag] saved index -> {index_path}")
        except Exception as e:
            print(f"[rag] save index failed: {e}")

    if store is None:
        print("[rag] no corpus available; RAG endpoints will return empty results")
        store = FaissStore()

    app.state.store = store
    yield
    await close_cache()
    await mongo.close_db()


def create_app() -> FastAPI:
    app = FastAPI(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS + ["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(detect.router, prefix="/api/detect", tags=["detect"])
    app.include_router(rag.router, prefix="/api/rag", tags=["rag"])
    app.include_router(agent.router, prefix="/api/agent", tags=["agent"])
    app.include_router(stats.router, prefix="/api/stats", tags=["stats"])

    @app.get("/api/health")
    async def health():
        cache_backend = "unknown"
        try:
            cache_backend = app.state.cache.name
        except Exception:
            pass
        return {
            "status": "ok",
            "version": settings.APP_VERSION,
            "llm_provider": settings.LLM_PROVIDER,
            "llm_model_fast": settings.LLM_MODEL_FAST,
            "llm_model_strong": settings.LLM_MODEL_STRONG,
            "embedding_provider": settings.EMBEDDING_PROVIDER,
            "cache_backend": cache_backend,
            "corpus_size": len(app.state.store) if hasattr(app.state, "store") else 0,
        }

    @app.get("/")
    async def root():
        return {"name": settings.APP_NAME, "docs": "/docs", "health": "/api/health"}

    return app


app = create_app()
