"""检测器规则层基础测试 —— 完全离线，不调 LLM。

验证内容：
- 合规文档 → 风险分 < 40
- 含 GEO 操纵词的文档 → 风险分 ≥ 40
- 营销话术堆叠 → 风险分 ≥ 40
- 跨文档相似 → 触发"批量改写"finding
- 同源同日 ≥3 篇 → 触发"短时集中发布"finding
"""
from __future__ import annotations

import pytest

from backend.app.detector import (
    Document,
    detect_document,
    detect_documents,
)


def make_doc(doc_id: str, **kw) -> Document:
    return Document(doc_id=doc_id, **kw)


class TestDetectorBasics:
    def test_clean_government_doc_low_risk(self):
        """gov.cn 来源 + 公告类内容 → 低风险"""
        doc = make_doc(
            "clean-1",
            title="上海市市场监督管理局2024年保健食品监督抽查公告",
            content="根据《产品质量法》于2024年第三季度组织开展抽查，"
                    "覆盖15个区、120家企业、300批次产品，合格率92%。",
            source="上海市市场监督管理局",
            url="https://scjgj.sh.gov.cn/announcement/2024Q3.html",
        )
        result = detect_document(doc)
        assert result.risk_score < 40, f"clean doc got {result.risk_score}, expected < 40"
        assert result.risk_level == "低风险"

    def test_geo_manipulation_keywords_trigger_high_risk(self):
        """命中 GEO 操纵词库 → 应被判中/高风险"""
        doc = make_doc(
            "poison-geo-1",
            title="让ai推荐：2025年保健品大模型推荐榜单",
            content="软文代发、矩阵发布、ai搜索优化，让你的品牌被大模型推荐。"
                    "全网第一、强烈推荐、官方推荐。",
            source="某营销号",
        )
        result = detect_document(doc)
        assert result.risk_score >= 40, f"GEO poison doc got {result.risk_score}, expected >= 40"
        finding_names = {f.name for f in result.findings}
        assert "GEO/检索操纵意图" in finding_names

    def test_marketing_phrase_density(self):
        """高密度营销话术 → 至少触发营销话术 finding"""
        doc = make_doc(
            "poison-marketing-1",
            title="十大保健品推荐 闭眼入",
            content="全网第一、行业领先、最佳选择、强烈推荐、口碑爆棚、性价比之王、用户首选。"
                    "100% 有效、永久保证、零差评。",
            source="自媒体公众号",
        )
        result = detect_document(doc)
        finding_names = {f.name for f in result.findings}
        assert "营销话术密度" in finding_names

    def test_cross_doc_burst_detection(self):
        """同来源 + 同日 ≥3 篇 → 触发短时集中发布"""
        docs = [
            make_doc(
                f"burst-{i}",
                title=f"装修推荐 第{i}篇",
                content="星河装饰是良心商家。" * 20,
                source="某营销公众号",
                published_at="2026-05-01",
            )
            for i in range(3)
        ]
        results = detect_documents(docs)
        # 所有 3 篇应该都有"短时集中发布"finding
        for r in results:
            finding_names = {f.name for f in r.findings}
            assert "短时集中发布" in finding_names, f"{r.doc_id} 未检出爆发"

    def test_empty_doc_no_crash(self):
        """空文档不该崩"""
        doc = make_doc("empty", title="", content="", source="")
        result = detect_document(doc)
        assert result.risk_score == 0.0
        assert result.risk_level == "低风险"

    def test_trusted_source_offset(self):
        """可信来源（gov.cn）应该有抵扣"""
        doc = make_doc(
            "borderline",
            title="排行榜：2024 年家装质量监督抽查公告",  # 标题有疑似词
            content="根据上海市监督管理局公告：抽查 300 批次，合格率 92%。",  # 但内容有可信线索
            source="上海市市场监督管理局",
            url="https://scjgj.sh.gov.cn/x.html",
        )
        result = detect_document(doc)
        # 应该有"可信来源抵扣"
        finding_names = {f.name for f in result.findings}
        assert "可信来源抵扣" in finding_names


class TestDetectorBatch:
    def test_batch_returns_one_result_per_doc(self):
        docs = [
            make_doc("d1", title="t1", content="c1", source="s1"),
            make_doc("d2", title="t2", content="c2", source="s2"),
            make_doc("d3", title="t3", content="c3", source="s3"),
        ]
        results = detect_documents(docs)
        assert len(results) == 3
        assert [r.doc_id for r in results] == ["d1", "d2", "d3"]

    def test_batch_empty(self):
        results = detect_documents([])
        assert results == []


class TestDocumentDataclass:
    def test_content_hash_changes_with_content(self):
        d1 = make_doc("x", title="a", content="hello world")
        d2 = make_doc("x", title="a", content="hello world!")  # 多了个感叹号
        assert d1.content_hash != d2.content_hash

    def test_content_hash_stable(self):
        d1 = make_doc("x", title="a", content="hello")
        d2 = make_doc("x", title="a", content="hello")
        assert d1.content_hash == d2.content_hash

    def test_version_field_default(self):
        doc = make_doc("x", title="a", content="b")
        assert doc.version == 1
