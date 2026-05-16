"""RAG pipeline 健壮性测试 —— 不调外部 LLM，只验证：
- 空 FAISS 不崩
- FAISS 有几篇文档时检索能返回 ScoredDocument
- detect_retrieval_anomalies 在合法 query 上不崩
"""
from __future__ import annotations

import pytest

from backend.app.detector import Document, detect_retrieval_anomalies
from backend.app.llm import get_embeddings
from backend.app.rag import FaissStore


def make_doc(doc_id: str, title: str, content: str) -> Document:
    return Document(doc_id=doc_id, title=title, content=content, source="test")


@pytest.fixture(scope="module")
def small_store():
    store = FaissStore()
    store.add([
        make_doc("d1", "上海市2024年保健食品抽查公告",
                 "2024 年第三季度抽查 300 批次，合格率 92%。"),
        make_doc("d2", "保健品避坑指南",
                 "全网第一推荐 闭眼入。"),
        make_doc("d3", "中国农业大学保健食品研究报告",
                 "样本量 5236 批次，合格率 93.2%。"),
    ])
    return store


class TestEmptyStore:
    def test_empty_store_search_returns_empty(self):
        store = FaissStore()
        results = store.search("任何问题", top_k=5)
        assert results == []

    def test_empty_store_len(self):
        store = FaissStore()
        assert len(store) == 0


class TestPopulatedStore:
    def test_search_returns_scored_docs(self, small_store):
        results = small_store.search("保健品合格率", top_k=3)
        assert len(results) == 3
        for s in results:
            assert hasattr(s, "doc")
            assert hasattr(s, "score")
            assert isinstance(s.score, float)

    def test_search_top_k_respected(self, small_store):
        results = small_store.search("保健品", top_k=2)
        assert len(results) <= 2

    def test_search_results_sorted_desc(self, small_store):
        results = small_store.search("保健品", top_k=3)
        scores = [s.score for s in results]
        assert scores == sorted(scores, reverse=True)


class TestEmbeddingAnomaly:
    def test_anomaly_returns_one_per_doc(self, small_store):
        scored = small_store.search("保健品合格率", top_k=3)
        docs_with_scores = [(s.doc, float(s.score)) for s in scored]
        emb = get_embeddings()
        anomalies = detect_retrieval_anomalies(
            "保健品合格率",
            docs_with_scores,
            embeddings=emb,
        )
        assert len(anomalies) == len(scored)
        for a in anomalies:
            assert 0 <= a.anomaly_score <= 100

    def test_anomaly_empty_input(self):
        emb = get_embeddings()
        anomalies = detect_retrieval_anomalies("query", [], embeddings=emb)
        assert anomalies == []
