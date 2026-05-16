"""Agent 接口：LangGraph 多步 RAG 安全 Agent。"""
from __future__ import annotations

from fastapi import APIRouter, Request

from ..agent import build_rag_safety_graph
from ..schemas import AgentRunIn

router = APIRouter()


@router.post("/run")
async def agent_run(payload: AgentRunIn, request: Request):
    graph = build_rag_safety_graph(
        request.app.state.store,
        top_k=payload.top_k,
        threshold=payload.threshold,
    )
    final = await graph.ainvoke({
        "question": payload.question,
        "cache": getattr(request.app.state, "cache", None),
    })
    return {
        "question": final.get("question"),
        "answer": final.get("answer"),
        "intent": final.get("intent", {}),
        "trace": final.get("trace", []),
        "tool_trace": final.get("tool_trace", []),
        "retrieved": final.get("retrieved", []),
        "filtered": final.get("filtered", []),
        "blocked": final.get("blocked", []),
        "verification": final.get("verification", {}),
        "attempts": final.get("attempts", 0),
    }
