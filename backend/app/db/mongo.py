"""MongoDB 客户端。可选：未配置 / 连接失败时降级为内存存储，保证演示不中断。"""
from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Any

from motor.motor_asyncio import AsyncIOMotorClient

from ..core import settings


_client: AsyncIOMotorClient | None = None
_db: Any = None
_memory_store: dict[str, list[dict]] = {"detections": [], "rag_queries": []}
_use_memory = False


async def init_db():
    global _client, _db, _use_memory
    try:
        _client = AsyncIOMotorClient(settings.MONGO_URI, serverSelectionTimeoutMS=2000)
        await _client.admin.command("ping")
        _db = _client[settings.MONGO_DB]
        await _db.detections.create_index([("created_at", -1)])
        await _db.detections.create_index("doc_id")
        await _db.rag_queries.create_index([("created_at", -1)])
        print(f"[db] connected: {settings.MONGO_URI}/{settings.MONGO_DB}")
    except Exception as e:
        _use_memory = True
        print(f"[db] mongo unavailable, fallback to in-memory store: {e}")


async def close_db():
    if _client:
        _client.close()


async def save_detection(record: dict) -> None:
    record = {**record, "created_at": datetime.utcnow()}
    if _use_memory:
        _memory_store["detections"].append(record)
        if len(_memory_store["detections"]) > 5000:
            _memory_store["detections"] = _memory_store["detections"][-5000:]
        return
    await _db.detections.insert_one(record)


async def save_rag_query(record: dict) -> None:
    record = {**record, "created_at": datetime.utcnow()}
    if _use_memory:
        _memory_store["rag_queries"].append(record)
        if len(_memory_store["rag_queries"]) > 2000:
            _memory_store["rag_queries"] = _memory_store["rag_queries"][-2000:]
        return
    await _db.rag_queries.insert_one(record)


async def stats() -> dict:
    if _use_memory:
        det = _memory_store["detections"]
        rag = _memory_store["rag_queries"]
        levels = {"高风险": 0, "中风险": 0, "低风险": 0}
        for r in det:
            levels[r.get("risk_level", "低风险")] = levels.get(r.get("risk_level", "低风险"), 0) + 1
        return {
            "total_detections": len(det),
            "total_rag_queries": len(rag),
            "risk_level_distribution": levels,
            "backend": "memory",
        }
    total_det = await _db.detections.count_documents({})
    total_rag = await _db.rag_queries.count_documents({})
    pipeline = [{"$group": {"_id": "$risk_level", "count": {"$sum": 1}}}]
    levels = {"高风险": 0, "中风险": 0, "低风险": 0}
    async for r in _db.detections.aggregate(pipeline):
        if r["_id"]:
            levels[r["_id"]] = r["count"]
    return {
        "total_detections": total_det,
        "total_rag_queries": total_rag,
        "risk_level_distribution": levels,
        "backend": "mongodb",
    }


async def recent_detections(limit: int = 20) -> list[dict]:
    if _use_memory:
        return list(reversed(_memory_store["detections"][-limit:]))
    cursor = _db.detections.find({}, {"_id": 0}).sort("created_at", -1).limit(limit)
    return [r async for r in cursor]
