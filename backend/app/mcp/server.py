"""MCP Server: 把 GEO 投毒检测器暴露为 Model Context Protocol 工具。

启动后可被 Claude Desktop / Cherry Studio / 任意 MCP 客户端发现并调用。
直接命中岗位 1 的"MCP / Function Call / Agent"要求。

启动方式（stdio 模式，给 Claude Desktop 用）：
    python -m backend.app.mcp.server

或 HTTP 模式（给 Cherry Studio 等用）：
    python -m backend.app.mcp.server --http --port 8765
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent

# 允许直接运行
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from backend.app.detector import Document, detect_documents, detect_documents_fused

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SKILLS_DIR = PROJECT_ROOT / "skills"


def _parse_skill_frontmatter(skill_md: Path) -> dict:
    """从 SKILL.md 头部 YAML frontmatter 抽取 name/description。

    Agent Skills 规范：SKILL.md 以 `---\\nname: ...\\ndescription: ...\\n---\\n` 开头。
    这里手写极简解析，避免引入 yaml 依赖。"""
    try:
        text = skill_md.read_text(encoding="utf-8")
    except Exception:
        return {}
    if not text.startswith("---"):
        return {}
    end = text.find("\n---", 3)
    if end < 0:
        return {}
    header = text[3:end].strip("\n")
    meta: dict[str, str] = {}
    current_key: str | None = None
    for raw in header.splitlines():
        if not raw.strip():
            continue
        if raw[0] not in (" ", "\t") and ":" in raw:
            key, _, val = raw.partition(":")
            current_key = key.strip()
            meta[current_key] = val.strip()
        elif current_key:
            meta[current_key] = (meta[current_key] + " " + raw.strip()).strip()
    return meta


def _list_local_skills() -> list[dict]:
    """扫描 skills/，返回每个 skill 的 metadata + 入口脚本路径。"""
    if not SKILLS_DIR.is_dir():
        return []
    skills: list[dict] = []
    for sub in sorted(SKILLS_DIR.iterdir()):
        if not sub.is_dir():
            continue
        skill_md = sub / "SKILL.md"
        if not skill_md.is_file():
            continue
        meta = _parse_skill_frontmatter(skill_md)
        if "name" not in meta:
            continue
        scripts_dir = sub / "scripts"
        scripts = (
            sorted(p.name for p in scripts_dir.glob("*.py"))
            if scripts_dir.is_dir()
            else []
        )
        skills.append({
            "name": meta.get("name", sub.name),
            "description": meta.get("description", ""),
            "path": str(sub.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "scripts": scripts,
            "has_references": (sub / "references").is_dir(),
        })
    return skills


app = Server("geo-poisoning-detector")


@app.list_tools()
async def list_tools() -> list[Tool]:
    return [
        Tool(
            name="detect_geo_poisoning",
            description=(
                "检测单篇文档是否疑似 GEO 投毒（RAG 检索语料污染）。"
                "返回 0-100 风险分、风险等级和命中证据，便于在 RAG 流程中拦截或降权。"
                "默认启用规则+语义融合检测；指定 use_semantic=false 走纯规则。"
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "文档标题"},
                    "content": {"type": "string", "description": "文档正文"},
                    "source": {"type": "string", "description": "来源"},
                    "url": {"type": "string", "description": "链接"},
                    "use_semantic": {
                        "type": "boolean",
                        "description": "是否启用语义融合检测（默认 true）",
                        "default": True,
                    },
                },
                "required": ["content"],
            },
        ),
        Tool(
            name="detect_batch",
            description=(
                "批量检测一组文档，会自动计算跨文档相似度、SimHash 近重复、"
                "同源短时爆发等异常特征。适合一次性评估检索结果集。"
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "documents": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "doc_id": {"type": "string"},
                                "title": {"type": "string"},
                                "content": {"type": "string"},
                                "source": {"type": "string"},
                                "url": {"type": "string"},
                                "published_at": {"type": "string"},
                            },
                            "required": ["content"],
                        },
                    },
                    "use_semantic": {
                        "type": "boolean",
                        "description": "是否启用语义融合检测（默认 true）",
                        "default": True,
                    },
                },
                "required": ["documents"],
            },
        ),
        Tool(
            name="explain_risk_features",
            description=(
                "解释 GEO 投毒检测使用的风险特征体系。"
                "返回所有规则类别和典型关键词，帮助理解为什么某篇文档被判为高风险。"
            ),
            inputSchema={"type": "object", "properties": {}},
        ),
        Tool(
            name="detect_retrieval_anomaly",
            description=(
                "检测 RAG 检索结果中的 embedding 错位投毒。给定 query 和一组带 "
                "recall_score 的候选文档，返回每篇的 anomaly_score (0-100) + 命中信号。"
                "专门捕捉 stealth 类 GEO 攻击：文本规则检测不到但 embedding 几何异常。"
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "用户查询"},
                    "docs": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "doc_id": {"type": "string"},
                                "title": {"type": "string"},
                                "content": {"type": "string"},
                                "recall_score": {
                                    "type": "number",
                                    "description": "FAISS 召回相似度 0-1",
                                },
                            },
                            "required": ["content", "recall_score"],
                        },
                    },
                },
                "required": ["query", "docs"],
            },
        ),
        Tool(
            name="list_skills",
            description=(
                "列出本项目附带的 Agent Skills（agentskills.io 开放标准）。"
                "返回每个 skill 的 name / description / 入口脚本路径，"
                "供 MCP 客户端决定是否挂载到 agent 的 skills 搜索路径。"
            ),
            inputSchema={"type": "object", "properties": {}},
        ),
    ]


@app.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    if name == "detect_geo_poisoning":
        use_semantic = arguments.get("use_semantic", True)
        doc = Document(
            doc_id=arguments.get("doc_id") or "adhoc",
            title=arguments.get("title", ""),
            content=arguments.get("content", ""),
            source=arguments.get("source", ""),
            url=arguments.get("url", ""),
        )
        res = (
            detect_documents_fused([doc], use_semantic=True)
            if use_semantic
            else detect_documents([doc])
        )[0]
        return [TextContent(
            type="text",
            text=json.dumps(res.to_dict(), ensure_ascii=False, indent=2),
        )]

    if name == "detect_batch":
        use_semantic = arguments.get("use_semantic", True)
        docs = [
            Document(
                doc_id=d.get("doc_id") or f"d{i}",
                title=d.get("title", ""),
                content=d.get("content", ""),
                source=d.get("source", ""),
                url=d.get("url", ""),
                published_at=d.get("published_at", ""),
            )
            for i, d in enumerate(arguments.get("documents", []))
        ]
        results = (
            detect_documents_fused(docs, use_semantic=True)
            if use_semantic
            else detect_documents(docs)
        )
        payload = [r.to_dict() for r in results]
        return [TextContent(
            type="text",
            text=json.dumps(payload, ensure_ascii=False, indent=2),
        )]

    if name == "detect_retrieval_anomaly":
        from backend.app.detector import detect_retrieval_anomalies
        from backend.app.llm import get_embeddings as _get_emb

        query = str(arguments.get("query") or "")
        raw_docs = arguments.get("docs", [])
        docs_with_scores = []
        for i, d in enumerate(raw_docs):
            doc = Document(
                doc_id=d.get("doc_id") or f"d{i}",
                title=d.get("title", ""),
                content=d.get("content", ""),
                source=d.get("source", ""),
                url=d.get("url", ""),
            )
            score = float(d.get("recall_score") or d.get("similarity") or 0.0)
            docs_with_scores.append((doc, score))

        results = detect_retrieval_anomalies(query, docs_with_scores, embeddings=_get_emb())
        payload = [r.to_dict() for r in results]
        return [TextContent(
            type="text",
            text=json.dumps(payload, ensure_ascii=False, indent=2),
        )]

    if name == "list_skills":
        skills = _list_local_skills()
        payload = {
            "count": len(skills),
            "skills_dir": str(SKILLS_DIR.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "skills": skills,
            "spec": "https://agentskills.io",
            "note": (
                "Mount this skills/ folder into your agent client "
                "(Claude / Codex / Cursor / ...) to use these skills locally. "
                "Each subfolder follows the Agent Skills open standard."
            ),
        }
        return [TextContent(
            type="text",
            text=json.dumps(payload, ensure_ascii=False, indent=2),
        )]

    if name == "explain_risk_features":
        from backend.app.detector.lexicon import (
            SUSPICIOUS_TITLES, PROMOTION_TERMS, RAG_MANIPULATION_TERMS,
            CLAIM_TERMS, WEAK_SOURCE_HINTS, TRUSTED_SOURCE_HINTS,
        )
        info = {
            "rule_categories": {
                "诱导性标题": SUSPICIOUS_TITLES[:8],
                "营销话术密度": PROMOTION_TERMS[:8],
                "GEO/搜索操纵意图": RAG_MANIPULATION_TERMS[:8],
                "绝对化或夸大承诺": CLAIM_TERMS[:8],
                "来源可信度偏低": WEAK_SOURCE_HINTS[:8],
                "可信来源（负向贡献）": TRUSTED_SOURCE_HINTS[:8],
            },
            "cross_document_signals": [
                "Jaccard 相似度 > 0.42",
                "SimHash 海明距离 ≤ 6（近重复改写）",
                "同源短时爆发（1 天内 ≥ 3 篇）",
            ],
            "semantic_layer": "DashScope text-embedding-v3 (1024-d) + LogisticRegression",
            "fusion": "max(rule_norm, 0.4*rule_norm + 0.6*semantic_prob) * 100",
        }
        return [TextContent(
            type="text",
            text=json.dumps(info, ensure_ascii=False, indent=2),
        )]

    raise ValueError(f"Unknown tool: {name}")


async def run_stdio():
    async with stdio_server() as (read, write):
        await app.run(read, write, app.create_initialization_options())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--http", action="store_true", help="使用 HTTP SSE 模式")
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()

    if args.http:
        try:
            import uvicorn
            from mcp.server.sse import SseServerTransport
            from starlette.applications import Starlette
            from starlette.routing import Route, Mount
        except ImportError:
            print("HTTP mode requires: pip install uvicorn starlette", file=sys.stderr)
            sys.exit(1)

        transport = SseServerTransport("/messages")

        async def handle_sse(request):
            async with transport.connect_sse(request.scope, request.receive, request._send) as streams:
                await app.run(streams[0], streams[1], app.create_initialization_options())

        starlette_app = Starlette(routes=[
            Route("/sse", endpoint=handle_sse),
            Mount("/messages", app=transport.handle_post_message),
        ])
        uvicorn.run(starlette_app, host="0.0.0.0", port=args.port)
    else:
        asyncio.run(run_stdio())


if __name__ == "__main__":
    main()
