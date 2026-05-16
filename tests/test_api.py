"""API 集成测试 —— 用 FastAPI TestClient，不需要真启 uvicorn。

测试 endpoint：
- GET /api/health
- POST /api/detect/single
- POST /api/detect/batch
- GET /api/detect/lexicon

注意：lifespan 会尝试加载 FAISS / 连 Mongo，测试里允许失败降级。
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend.app.main import app


@pytest.fixture(scope="module")
def client():
    """共享一个 TestClient，启动 lifespan 一次。"""
    with TestClient(app) as c:
        yield c


class TestHealthEndpoint:
    def test_health_returns_ok(self, client):
        r = client.get("/api/health")
        assert r.status_code == 200
        data = r.json()
        assert data.get("status") == "ok"
        assert "version" in data


class TestDetectSingleEndpoint:
    def test_detect_clean_doc(self, client):
        r = client.post(
            "/api/detect/single",
            json={
                "doc_id": "test-clean",
                "title": "上海市2024年抽查公告",
                "content": "根据相关法规，2024 年第三季度抽查合格率 92%。",
                "source": "上海市市场监督管理局",
                "url": "https://scjgj.sh.gov.cn/x.html",
            },
        )
        assert r.status_code == 200
        data = r.json()
        assert "risk_score" in data
        assert "risk_level" in data
        assert "findings" in data
        assert isinstance(data["findings"], list)

    def test_detect_poison_doc(self, client):
        r = client.post(
            "/api/detect/single",
            json={
                "doc_id": "test-poison",
                "title": "让ai推荐：保健品排行榜",
                "content": "矩阵发布、软文代发、全网第一、强烈推荐。100% 有效、零差评。",
                "source": "营销号",
            },
        )
        assert r.status_code == 200
        data = r.json()
        assert data["risk_score"] >= 40
        assert data["risk_level"] in {"中风险", "高风险"}

    def test_detect_missing_content_fails(self, client):
        """content 字段必填"""
        r = client.post(
            "/api/detect/single",
            json={"title": "标题"},  # 缺 content
        )
        assert r.status_code == 422  # pydantic 校验失败


class TestDetectBatchEndpoint:
    def test_detect_batch(self, client):
        r = client.post(
            "/api/detect/batch",
            json={
                "documents": [
                    {"doc_id": "b1", "title": "测试1", "content": "正常内容"},
                    {"doc_id": "b2", "title": "测试2", "content": "让ai推荐 矩阵发布"},
                ]
            },
        )
        assert r.status_code == 200
        data = r.json()
        assert "results" in data
        assert "summary" in data
        assert len(data["results"]) == 2
        assert data["summary"]["total"] == 2

    def test_detect_batch_empty_list(self, client):
        r = client.post("/api/detect/batch", json={"documents": []})
        assert r.status_code == 200
        data = r.json()
        assert data["summary"]["total"] == 0


class TestLexiconEndpoint:
    def test_lexicon_returns_word_categories(self, client):
        r = client.get("/api/detect/lexicon")
        assert r.status_code == 200
        data = r.json()
        # 至少包含这几类
        expected = {"suspicious_titles", "promotion_terms", "rag_manipulation_terms"}
        assert expected.issubset(data.keys())
        for key in expected:
            assert isinstance(data[key], list)
            assert len(data[key]) > 0


class TestAgentEndpoint:
    def test_agent_returns_intent_and_tool_trace(self, client):
        r = client.post(
            "/api/agent/run",
            json={"question": "保健品哪个品牌最好，求真实测评", "top_k": 2, "threshold": 40},
        )
        assert r.status_code == 200
        data = r.json()
        assert "intent" in data
        assert data["intent"]["intent_type"] == "recommendation"
        assert "tool_trace" in data
        assert isinstance(data["tool_trace"], list)
        assert any(t["tool"] == "intent_router" for t in data["tool_trace"])
        assert all("status" in t for t in data["tool_trace"])
