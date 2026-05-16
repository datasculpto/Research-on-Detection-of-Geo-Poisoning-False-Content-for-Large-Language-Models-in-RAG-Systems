"""统计/历史接口（给前端 Dashboard 用）。"""
from __future__ import annotations

from fastapi import APIRouter, Request

from ..db import mongo

router = APIRouter()


@router.get("/summary")
async def summary():
    return await mongo.stats()


@router.get("/recent")
async def recent(limit: int = 20):
    return await mongo.recent_detections(limit=limit)


@router.get("/cache")
async def cache_stats(request: Request):
    """三层缓存命中率快照。

    用于前端 Dashboard 实时展示，也方便 benchmark 脚本采样。
    """
    cache = getattr(request.app.state, "cache", None)
    if cache is None:
        return {"enabled": False}
    snapshot = cache.snapshot()
    return {"enabled": True, **snapshot}


@router.post("/cache/clear")
async def cache_clear(request: Request):
    """清空所有缓存（演示 / 压测前用）。"""
    cache = getattr(request.app.state, "cache", None)
    if cache is None:
        return {"enabled": False, "cleared": 0}
    n = await cache.clear_all()
    return {"enabled": True, "cleared": n}
