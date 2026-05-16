from backend.app.agent.graph import node_decide


class TestAgentDecisionPolicy:
    def test_anomaly_trigger_blocks_even_below_risk_threshold(self):
        state = {
            "retrieved": [
                {"doc_id": "d1", "title": "正常标题", "content": "正文", "source": "test"},
            ],
            "detections": [
                {"doc_id": "d1", "risk_score": 12.0, "risk_level": "低风险"},
            ],
            "anomalies": [
                {"doc_id": "d1", "anomaly_score": 35.0},
            ],
            "trace": [],
            "attempts": 1,
        }

        out = node_decide(threshold=40.0)(state)

        assert out["decision"] == "rewrite"
        assert len(out["blocked"]) == 1
        assert out["blocked"][0]["blocked_by"] == "anomaly_trigger"
        assert out["filtered"] == []
