"""检测相关接口：单篇检测、批量检测、获取词库。"""
from __future__ import annotations

from fastapi import APIRouter, Request

from ..db import mongo
from ..detector import Document, detect_documents_with_cache
from ..detector.lexicon import (
    SUSPICIOUS_TITLES, PROMOTION_TERMS, RAG_MANIPULATION_TERMS,
    CLAIM_TERMS, WEAK_SOURCE_HINTS, TRUSTED_SOURCE_HINTS,
)
from ..schemas import DocumentIn, DetectionOut, BatchDetectIn, BatchDetectOut

router = APIRouter()


def _to_out(d) -> dict:
    return d.to_dict()


@router.post("/single", response_model=DetectionOut)
async def detect_single(doc: DocumentIn, request: Request):
    """单文档检测（不做跨文档相似度分析）。"""
    document = Document(
        doc_id=doc.doc_id or "adhoc",
        title=doc.title, content=doc.content,
        source=doc.source, url=doc.url, published_at=doc.published_at,
    )
    cache = getattr(request.app.state, "cache", None)
    result = (await detect_documents_with_cache([document], cache=cache))[0]
    await mongo.save_detection(result.to_dict())
    return result.to_dict()


@router.post("/batch", response_model=BatchDetectOut)
async def detect_batch(payload: BatchDetectIn, request: Request):
    """批量检测，自动启用跨文档相似度/同源爆发统计 + L1 缓存。"""
    documents = [
        Document(
            doc_id=d.doc_id or f"d{i+1}",
            title=d.title, content=d.content,
            source=d.source, url=d.url, published_at=d.published_at,
        )
        for i, d in enumerate(payload.documents)
    ]
    cache = getattr(request.app.state, "cache", None)
    results = await detect_documents_with_cache(documents, cache=cache)

    levels = {"高风险": 0, "中风险": 0, "低风险": 0}
    top_features: dict[str, int] = {}
    for r in results:
        levels[r.risk_level] = levels.get(r.risk_level, 0) + 1
        for f in r.findings:
            if f.score > 0:
                top_features[f.name] = top_features.get(f.name, 0) + 1
        await mongo.save_detection(r.to_dict())

    summary = {
        "total": len(results),
        "average_risk_score": round(
            sum(r.risk_score for r in results) / max(1, len(results)), 2
        ),
        "risk_level_distribution": levels,
        "top_risk_features": dict(
            sorted(top_features.items(), key=lambda kv: kv[1], reverse=True)[:8]
        ),
    }
    return {"results": [r.to_dict() for r in results], "summary": summary}


@router.get("/lexicon")
async def get_lexicon():
    """返回词库（前端展示规则用）。"""
    return {
        "suspicious_titles": SUSPICIOUS_TITLES,
        "promotion_terms": PROMOTION_TERMS,
        "rag_manipulation_terms": RAG_MANIPULATION_TERMS,
        "claim_terms": CLAIM_TERMS,
        "weak_source_hints": WEAK_SOURCE_HINTS,
        "trusted_source_hints": TRUSTED_SOURCE_HINTS,
    }
