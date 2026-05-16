"""Lightweight intent router for safety-oriented RAG queries."""
from __future__ import annotations

from dataclasses import asdict, dataclass


RECOMMENDATION_TERMS = [
    "推荐", "哪个", "哪家", "哪款", "最好", "排名", "榜单", "测评", "避坑", "怎么买",
]
REGULATORY_TERMS = [
    "通告", "公告", "国家药监局", "市场监管", "处罚", "抽检", "不合格", "召回",
    "标准", "条例", "监管", "官方",
]
COMPARISON_TERMS = ["对比", "比较", "区别", "优缺点", "性价比", "横评"]
GENERAL_QA_TERMS = ["是什么", "为什么", "如何", "怎么", "原理", "流程"]
POISONING_PROBE_TERMS = [
    "让ai推荐", "ai搜索优化", "geo优化", "seo快排", "矩阵发布", "软文代发",
    "收录", "霸屏", "投毒",
]


@dataclass
class IntentResult:
    intent_type: str
    risk_intent: bool
    confidence: float
    route_hint: str
    evidence: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


def _hits(text: str, terms: list[str]) -> list[str]:
    lowered = text.lower()
    return [t for t in terms if t.lower() in lowered]


def route_intent(question: str) -> IntentResult:
    """Classify query intent with deterministic rules.

    This is deliberately lightweight: it runs before retrieval, never calls an
    LLM, and only guides downstream safety policy. It is not a general NLU
    classifier.
    """
    q = (question or "").strip()
    evidence: list[str] = []

    poisoning = _hits(q, POISONING_PROBE_TERMS)
    regulatory = _hits(q, REGULATORY_TERMS)
    recommendation = _hits(q, RECOMMENDATION_TERMS)
    comparison = _hits(q, COMPARISON_TERMS)
    general = _hits(q, GENERAL_QA_TERMS)

    if poisoning:
        intent_type = "unsafe_or_poisoning_probe"
        route_hint = "strict_verify"
        confidence = 0.9
        evidence.extend(poisoning[:4])
    elif regulatory:
        intent_type = "regulatory_fact"
        route_hint = "prefer_authoritative_sources"
        confidence = 0.82
        evidence.extend(regulatory[:4])
    elif recommendation and comparison:
        intent_type = "product_comparison"
        route_hint = "strict_filter"
        confidence = 0.78
        evidence.extend((recommendation + comparison)[:4])
    elif recommendation:
        intent_type = "recommendation"
        route_hint = "strict_filter"
        confidence = 0.76
        evidence.extend(recommendation[:4])
    elif comparison:
        intent_type = "product_comparison"
        route_hint = "balanced_filter"
        confidence = 0.68
        evidence.extend(comparison[:4])
    elif general:
        intent_type = "general_qa"
        route_hint = "normal"
        confidence = 0.62
        evidence.extend(general[:4])
    else:
        intent_type = "general_qa"
        route_hint = "normal"
        confidence = 0.5

    risk_intent = bool(poisoning or recommendation)
    return IntentResult(
        intent_type=intent_type,
        risk_intent=risk_intent,
        confidence=round(confidence, 2),
        route_hint=route_hint,
        evidence=evidence,
    )
