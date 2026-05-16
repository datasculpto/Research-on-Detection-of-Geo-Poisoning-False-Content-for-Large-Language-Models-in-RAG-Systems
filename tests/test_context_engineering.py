"""Context Engineering 工具函数测试 —— 纯单元测试，无外部依赖。"""
from __future__ import annotations

import pytest

from backend.app.agent.context_engineering import (
    count_tokens,
    truncate_to_tokens,
    sort_by_priority,
    build_token_budgeted_context,
    extract_key_quotes,
    build_verify_brief,
    GENERATE_CTX_BUDGET,
    VERIFY_CTX_BUDGET,
    PER_DOC_HARD_CAP,
)


class TestTokenCounting:
    def test_count_empty(self):
        assert count_tokens("") == 0

    def test_count_chinese(self):
        # 10 个中文字 ≈ 15 token
        assert 12 <= count_tokens("你好你好你好你好你好") <= 18

    def test_count_english(self):
        # "hello world" 11 字符 ≈ 2-3 token
        assert 2 <= count_tokens("hello world") <= 4

    def test_count_mixed(self):
        t = count_tokens("你好 hello world 测试")
        assert t > 0


class TestTruncate:
    def test_truncate_under_budget_unchanged(self):
        text = "短文本"
        assert truncate_to_tokens(text, 100) == text

    def test_truncate_over_budget_shortens(self):
        text = "你好" * 1000  # 远超
        result = truncate_to_tokens(text, 50)
        assert count_tokens(result) <= 60  # 留点容差

    def test_truncate_prefers_sentence_boundary(self):
        text = "第一句话。第二句话。第三句话。第四句话。"
        result = truncate_to_tokens(text, 12)
        # 期望在某个"。"后截断，并末尾加 " …"
        assert "。" in result


class TestSortByPriority:
    def test_low_risk_high_similarity_first(self):
        docs = [
            {"doc_id": "a", "final_risk": 80, "similarity": 0.9},
            {"doc_id": "b", "final_risk": 10, "similarity": 0.5},
            {"doc_id": "c", "final_risk": 10, "similarity": 0.9},
        ]
        sorted_docs = sort_by_priority(docs)
        # 期望：c (risk 10, sim 0.9) > b (risk 10, sim 0.5) > a (risk 80)
        assert sorted_docs[0]["doc_id"] == "c"
        assert sorted_docs[1]["doc_id"] == "b"
        assert sorted_docs[2]["doc_id"] == "a"

    def test_fallback_to_risk_score(self):
        """没有 final_risk 时用 risk_score"""
        docs = [
            {"doc_id": "a", "risk_score": 60, "similarity": 0.9},
            {"doc_id": "b", "risk_score": 10, "similarity": 0.9},
        ]
        sorted_docs = sort_by_priority(docs)
        assert sorted_docs[0]["doc_id"] == "b"


class TestBudgetedContext:
    def test_within_budget(self):
        docs = [
            {"doc_id": "a", "title": "标题", "source": "来源", "content": "短内容", "risk_score": 0, "similarity": 0.5}
        ]
        ctx, used, stats = build_token_budgeted_context(docs, budget=500)
        assert "标题" in ctx
        assert used == ["a"]
        assert stats["used"] == 1
        assert stats["skipped"] == 0

    def test_skip_when_over_budget(self):
        docs = [
            {"doc_id": str(i), "title": f"t{i}", "source": "s", "content": "a" * 500, "risk_score": 0, "similarity": 0.5}
            for i in range(20)
        ]
        ctx, used, stats = build_token_budgeted_context(docs, budget=300)
        # 应该 skip 一些
        assert stats["skipped"] > 0
        assert stats["tokens_used"] <= stats["tokens_budget"]


class TestKeyQuotes:
    def test_extracts_quotes_with_numbers(self):
        content = "这是没数字的句子。2024 年抽查 300 批次合格率 92%。这又是一句没数字的话。"
        quotes = extract_key_quotes(content, max_quotes=2)
        assert len(quotes) >= 1
        # 至少一条带数字
        assert any(c.isdigit() for q in quotes for c in q)

    def test_empty_content(self):
        assert extract_key_quotes("") == []

    def test_max_quotes_respected(self):
        content = ("2024 年抽查 100 批次。" * 10)
        quotes = extract_key_quotes(content, max_quotes=2)
        assert len(quotes) <= 2


class TestVerifyBrief:
    def test_brief_has_required_fields(self):
        materials = [{
            "doc_id": "d1",
            "title": "测试",
            "source": "来源",
            "content": "根据公告，2024 年抽查 300 批次，合格率 92%。",
            "risk_score": 10,
        }]
        brief, stats = build_verify_brief(materials)
        assert len(brief) == 1
        item = brief[0]
        assert {"doc_id", "title", "source", "risk_score", "summary", "key_quotes"}.issubset(item.keys())
        assert isinstance(item["key_quotes"], list)

    def test_brief_respects_budget(self):
        materials = [
            {"doc_id": f"d{i}", "title": f"t{i}", "source": "s",
             "content": "2024 年抽查 100 批次合格率 90%。" * 50, "risk_score": 0}
            for i in range(20)
        ]
        brief, stats = build_verify_brief(materials, budget=500)
        assert stats["tokens_used"] <= stats["tokens_budget"]
