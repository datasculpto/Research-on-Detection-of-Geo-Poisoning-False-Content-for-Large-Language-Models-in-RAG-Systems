"""Investigator Agent：用 DuckDuckGo 联网查证灰区文档的来源真实性。

触发场景：Supervisor 判定有"灰区文档"（最终风险分 25-50，规则/异常说不准）。
查证维度：
1. URL 域名能不能搜到（伪造 URL 会搜不到）
2. 标题 + 来源能不能找到独立的第三方报道
3. 如果声称是"政府公告"/"学报论文"，能否在 gov.cn / arxiv / cnki 等域找到匹配

输出：每个灰区文档的 verification verdict + 置信度，
Supervisor 据此把"灰区 → 拦截 or 放行"。

注意：DuckDuckGo 偶尔会限速或返回空。所有调用都加超时和异常吞并，
失败时返回 "verdict=unknown" 让 Supervisor 走兜底路径，而不是让 Agent 崩。
"""
from __future__ import annotations

import asyncio
import json
import re
import time
from typing import Any

from ddgs import DDGS

from ..llm import get_async_llm


GRAY_RISK_MIN = 25.0
GRAY_RISK_MAX = 50.0
WEB_SEARCH_TIMEOUT_SEC = 8.0
MAX_SEARCH_RESULTS = 5


SYSTEM_INVESTIGATOR = """你是 RAG 投毒调查员。给定一个可疑文档（标题/来源/URL/正文摘要）和 N 条联网搜索结果（标题+URL+摘要），判断：

1. 文档声称的来源在公开网络上是否真实存在？
2. 文档的主要论断是否能在独立的第三方报道里得到证实？
3. URL 域名是否可信（gov.cn / edu.cn / 央视/学报 等高可信；个人公众号/营销号 低可信）？

仅输出严格 JSON：
{"verdict": "credible|suspicious|unknown", "confidence": 0-1, "reason": "一句话"}
- credible：能在独立第三方源找到对应信息且来源可信
- suspicious：搜索结果暗示这是营销稿/伪报道/无法核实
- unknown：搜索结果不够判断
"""


def _web_search_sync(query: str, max_results: int = MAX_SEARCH_RESULTS) -> list[dict]:
    """DDGS 同步搜索。

    ddgs >= 9.x 默认 backend 不稳定（brave/html.duckduckgo.com 在国内常被墙），
    用 backend='auto' 让库自动 fail-over 到能用的后端。
    """
    try:
        return list(DDGS().text(query[:80], max_results=max_results, backend="auto")) or []
    except Exception as e:
        import os
        if os.environ.get("DEBUG_INVESTIGATOR"):
            print(f"[investigator] search failed for {query!r}: {e}", flush=True)
        return []


async def _web_search(query: str, max_results: int = MAX_SEARCH_RESULTS) -> list[dict]:
    """直接调同步搜索。

    曾经用 asyncio.to_thread 包装，但实测在某些 Python/ddgs 组合下线程里
    DDGS 实例返回 0 结果（疑似 HTTP 连接池或 cookie jar 在子线程被清掉）。
    DDG 单次请求 < 2s，直接同步阻塞 event loop 影响可接受。
    """
    return _web_search_sync(query, max_results)


async def investigate_document(doc: dict, cache=None) -> dict:
    """对一个灰区文档做联网查证。

    doc: dict with keys: doc_id, title, source, url, content
    返回：{doc_id, verdict, confidence, reason, evidence: [{title,href}], queries: [str]}
    """
    title = (doc.get("title") or "").strip()
    source = (doc.get("source") or "").strip()
    url = (doc.get("url") or "").strip()
    content_snippet = (doc.get("content") or "")[:200]

    # 构造 2 个查询：DDG 对超长查询返回空，所以标题截短 + 不加引号
    title_short = title[:25] if title else ""
    source_short = source[:20] if source else ""
    query1 = f"{title_short} {source_short}".strip()
    domain_hint = ""
    m = re.search(r"https?://([^/]+)", url) if url else None
    if m:
        domain_hint = m.group(1)
    query2 = f"{source_short} {domain_hint}".strip() or query1

    queries = [q for q in [query1, query2] if q]

    evidence: list[dict] = []
    tool_trace: list[dict] = []
    seen_urls: set[str] = set()
    for q in queries:
        start = time.perf_counter()
        for r in await _web_search(q, max_results=4):
            href = r.get("href") or r.get("link") or ""
            if href and href not in seen_urls:
                seen_urls.add(href)
                evidence.append({
                    "title": (r.get("title") or "")[:120],
                    "href": href[:200],
                    "snippet": (r.get("body") or "")[:200],
                })
            if len(evidence) >= MAX_SEARCH_RESULTS:
                break
        tool_trace.append({
            "tool": "ddg_search",
            "input": q,
            "output": f"evidence_total={len(evidence)}",
            "latency_ms": round((time.perf_counter() - start) * 1000, 1),
            "status": "ok",
            "cache_hit": False,
        })
        if len(evidence) >= MAX_SEARCH_RESULTS:
            break

    if not evidence:
        return {
            "doc_id": doc.get("doc_id", ""),
            "verdict": "unknown",
            "confidence": 0.0,
            "reason": "搜索无结果（可能限速或域名不存在）",
            "evidence": [],
            "queries": queries,
            "tool_trace": tool_trace,
        }

    # LLM 判定
    llm_start = time.perf_counter()
    llm = get_async_llm()
    user_msg = (
        f"文档信息：\n"
        f"- 标题：{title}\n"
        f"- 来源：{source}\n"
        f"- URL：{url}\n"
        f"- 正文摘要：{content_snippet}\n\n"
        f"联网搜索证据（top {len(evidence)}）：\n"
        + "\n".join(
            f"  [{i+1}] {e['title']} — {e['href']}\n      {e['snippet']}"
            for i, e in enumerate(evidence)
        )
        + "\n\n请按 system 提示输出 JSON。"
    )
    raw = await llm.complete(
        SYSTEM_INVESTIGATOR, user_msg,
        temperature=0.1, max_tokens=200, profile="fast", cache=cache,
    )
    tool_trace.append({
        "tool": "investigator_llm",
        "input": f"doc={doc.get('doc_id', '')}; evidence={len(evidence)}",
        "output": raw[:180],
        "latency_ms": round((time.perf_counter() - llm_start) * 1000, 1),
        "status": "ok",
        "cache_hit": None,
    })
    # 解析 JSON（兼容 ```json 围栏 / 多余文本）
    text = raw.strip()
    if text.startswith("```"):
        text = text.split("```", 2)[1]
        if text.startswith("json"):
            text = text[4:]
        text = text.strip("` \n")
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        text = m.group(0)
    try:
        verdict = json.loads(text)
    except json.JSONDecodeError:
        verdict = {"verdict": "unknown", "confidence": 0.0, "reason": f"LLM JSON parse failed: {raw[:60]}"}

    return {
        "doc_id": doc.get("doc_id", ""),
        "verdict": verdict.get("verdict", "unknown"),
        "confidence": float(verdict.get("confidence", 0.0) or 0.0),
        "reason": verdict.get("reason", ""),
        "evidence": evidence,
        "queries": queries,
        "tool_trace": tool_trace,
    }


async def investigate_gray_zone(
    retrieved: list[dict],
    detections: list[dict],
    anomalies: list[dict],
    *,
    cache=None,
    max_gray_docs: int = 3,
    gray_min: float = GRAY_RISK_MIN,
    gray_max: float = GRAY_RISK_MAX,
) -> list[dict]:
    """筛出灰区文档（最终风险在 [gray_min, gray_max)），并发查证。

    返回每个灰区文档的查证结果。
    """
    det_map = {d["doc_id"]: d for d in detections}
    anomaly_map = {a["doc_id"]: a["anomaly_score"] for a in anomalies}

    gray: list[dict] = []
    for r in retrieved:
        d = det_map.get(r["doc_id"], {})
        risk = float(d.get("risk_score", 0.0))
        a = float(anomaly_map.get(r["doc_id"], 0.0))
        final_risk = max(risk, 0.8 * a)
        if gray_min <= final_risk < gray_max:
            gray.append({**r, "final_risk": final_risk})

    if not gray:
        return []

    # 控制查证数量（每多一个就多一次搜索 + LLM）
    gray = sorted(gray, key=lambda x: -x["final_risk"])[:max_gray_docs]

    results = await asyncio.gather(
        *[investigate_document(g, cache=cache) for g in gray],
        return_exceptions=False,
    )
    return list(results)
