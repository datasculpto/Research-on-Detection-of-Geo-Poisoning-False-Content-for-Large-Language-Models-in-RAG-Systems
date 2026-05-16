"""把检测器和检索器包装为 LangChain Tool，便于嵌入任意 Agent。"""
from __future__ import annotations

from typing import Any

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from ..detector import Document, detect_documents
from ..rag import FaissStore


class DetectInput(BaseModel):
    title: str = Field(default="", description="文档标题")
    content: str = Field(description="文档正文")
    source: str = Field(default="", description="发布来源")
    url: str = Field(default="", description="链接")


def build_detector_tool():
    def _detect(title: str = "", content: str = "", source: str = "", url: str = "") -> dict:
        doc = Document(doc_id="adhoc", title=title, content=content, source=source, url=url)
        res = detect_documents([doc])[0]
        return res.to_dict()

    return StructuredTool.from_function(
        func=_detect,
        name="geo_poisoning_detect",
        description=(
            "GEO 投毒风险检测器。输入文档（title/content/source/url），"
            "返回 risk_score(0-100)、risk_level(高/中/低风险) 和命中证据 findings 列表。"
            "用于在 RAG 检索后判断材料是否可信。"
        ),
        args_schema=DetectInput,
    )


class RetrieveInput(BaseModel):
    query: str = Field(description="检索问题")
    top_k: int = Field(default=5, description="返回条数")


def build_retrieve_tool(store: FaissStore):
    def _retrieve(query: str, top_k: int = 5) -> list[dict]:
        scored = store.search(query, top_k=top_k)
        return [{
            "doc_id": s.doc.doc_id,
            "title": s.doc.title,
            "source": s.doc.source,
            "url": s.doc.url,
            "content": s.doc.content[:500],
            "similarity": round(s.score, 4),
        } for s in scored]

    return StructuredTool.from_function(
        func=_retrieve,
        name="rag_retrieve",
        description="从知识库检索与问题相关的文档。返回 top_k 篇候选材料。",
        args_schema=RetrieveInput,
    )
