"""请求/响应数据模型。"""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class DocumentIn(BaseModel):
    doc_id: Optional[str] = None
    title: str = ""
    content: str
    source: str = ""
    url: str = ""
    published_at: str = ""


class FindingOut(BaseModel):
    name: str
    score: float
    evidence: str


class DetectionOut(BaseModel):
    doc_id: str
    title: str
    source: str
    url: str
    published_at: str
    risk_score: float
    risk_level: str
    findings: list[FindingOut]


class BatchDetectIn(BaseModel):
    documents: list[DocumentIn]


class BatchDetectOut(BaseModel):
    results: list[DetectionOut]
    summary: dict


class RAGQueryIn(BaseModel):
    question: str
    apply_filter: bool = True
    top_k: int = Field(default=6, ge=1, le=20)


class RAGCompareIn(BaseModel):
    question: str
    top_k: int = Field(default=6, ge=1, le=20)


class AgentRunIn(BaseModel):
    question: str
    top_k: int = 6
    threshold: float = 40.0


class HealthOut(BaseModel):
    status: str
    version: str
    llm_provider: str
    embedding_provider: str
    corpus_size: int
