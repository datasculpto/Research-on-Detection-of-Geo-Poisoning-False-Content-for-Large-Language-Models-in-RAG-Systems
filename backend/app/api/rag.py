"""RAG 接口：检索 / 问答 / 过滤前后对比。"""
from __future__ import annotations

from fastapi import APIRouter, Request

from ..db import mongo
from ..rag import RAGPipeline
from ..schemas import RAGQueryIn, RAGCompareIn

router = APIRouter()


def _pipeline(request: Request, top_k: int = 6) -> RAGPipeline:
    return RAGPipeline(
        request.app.state.store,
        top_k=top_k,
        cache=getattr(request.app.state, "cache", None),
    )


@router.post("/query")
async def rag_query(payload: RAGQueryIn, request: Request):
    pipe = _pipeline(request, payload.top_k)
    result = await pipe.answer(payload.question, apply_filter=payload.apply_filter)
    record = result.to_dict()
    record["apply_filter"] = payload.apply_filter
    await mongo.save_rag_query(record)
    return record


@router.post("/compare")
async def rag_compare(payload: RAGCompareIn, request: Request):
    """同一问题在「未过滤」和「过滤后」语料下的回答对比。这是 demo 核心卖点。"""
    pipe = _pipeline(request, payload.top_k)
    comp = await pipe.compare(payload.question)
    record = comp.to_dict()
    await mongo.save_rag_query({
        "question": payload.question,
        "mode": "compare",
        "unfiltered_answer": comp.unfiltered.answer[:300],
        "filtered_answer": comp.filtered.answer[:300],
        "filtered_out_count": len(comp.filtered.filtered_out),
    })
    return record


@router.get("/corpus/size")
async def corpus_size(request: Request):
    store = request.app.state.store
    return {"size": len(store)}
