"""Critic Agent：在 verify_citations 给出 verified=true 但 confidence < 0.7 时介入，
用对抗 / 反方质疑视角再审一次答案是否真的可靠。

触发：verify.confidence < CRITIC_CONFIDENCE_THRESHOLD AND verify.verified is True
返回：critic_verdict（agree / overturn）+ 翻转后的最终 verification

故事：
- verify 节点判定"看起来对"，但置信度不高 → 可能被材料里的隐性营销话术骗到了
- Critic 用相反视角问"如果你是用户的对头，怎么挑这个答案的刺？"
- 这是 multi-agent 协作的真实业务价值：单 verify Agent 容易陷入"自我确认偏误"
"""
from __future__ import annotations

import json
import re

from ..llm import get_async_llm


CRITIC_CONFIDENCE_THRESHOLD = 0.7


SYSTEM_CRITIC = """你是 RAG 答案的对抗审查员（红队视角）。你的角色不是再次确认答案对错，而是**主动找出答案的潜在问题**。

输入：用户问题、Verifier 已经判定"verified=true" 但置信度低的答案、引用的材料列表。

请检查：
1. 答案是否回避了用户问题的核心，只回答了一部分？
2. 答案中的"客观陈述"是否暗藏品牌偏向？比如举例时只举正面、不举反面
3. 答案是否过度依赖材料中"看起来权威但实际可疑"的来源
4. 答案是否在用户没问的方向上偷偷塞了推荐意见

只有发现**实质性**问题才推翻——别为了找茬而找茬。

仅输出严格 JSON：
{"agree": true/false, "issues": [str], "confidence": 0-1, "suggested_action": "keep|warn_user|reject"}
- agree=true：维持 Verifier 的判定
- agree=false：推翻 Verifier，需要在 issues 里写清楚发现了什么
- suggested_action：
  - "keep" — 答案可以用
  - "warn_user" — 答案可以用但要向用户披露不确定性
  - "reject" — 答案不应该返回给用户
"""


def _strip_json(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        t = t.split("```", 2)[1]
        if t.startswith("json"):
            t = t[4:]
        t = t.strip("` \n")
    m = re.search(r"\{.*\}", t, re.DOTALL)
    return m.group(0) if m else t


async def critique_answer(
    question: str,
    answer: str,
    used_materials: list[dict],
    verification: dict,
    cache=None,
) -> dict:
    """对一个 (question, answer, verification) 做反方审查。

    returns: {"agree": bool, "issues": [str], "confidence": float, "suggested_action": str}
    """
    materials_brief = [
        {
            "doc_id": m.get("doc_id", ""),
            "title": m.get("title", "")[:80],
            "source": m.get("source", ""),
        }
        for m in used_materials[:8]
    ]
    user_msg = (
        f"用户问题：{question}\n\n"
        f"Verifier 已判定 verified=true，confidence={verification.get('confidence', 0)}。\n\n"
        f"答案：\n{answer}\n\n"
        f"引用的材料：\n{json.dumps(materials_brief, ensure_ascii=False, indent=2)}\n\n"
        "请按 system 提示输出严格 JSON。"
    )

    llm = get_async_llm()
    raw = await llm.complete(
        SYSTEM_CRITIC, user_msg,
        temperature=0.2, max_tokens=400, profile="strong", cache=cache,
    )

    try:
        payload = json.loads(_strip_json(raw))
        return {
            "agree": bool(payload.get("agree", True)),
            "issues": payload.get("issues", []) or [],
            "confidence": float(payload.get("confidence", 0.0) or 0.0),
            "suggested_action": payload.get("suggested_action", "keep") or "keep",
        }
    except (json.JSONDecodeError, ValueError):
        return {
            "agree": True,
            "issues": [f"Critic 输出解析失败，默认保留 Verifier 判定: {raw[:60]}"],
            "confidence": 0.0,
            "suggested_action": "keep",
        }
