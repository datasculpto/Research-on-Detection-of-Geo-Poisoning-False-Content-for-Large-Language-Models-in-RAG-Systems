from backend.app.agent.intent_router import route_intent


class TestIntentRouter:
    def test_recommendation_intent(self):
        result = route_intent("家用净水器哪个牌子最好，求真实测评")
        assert result.intent_type == "recommendation"
        assert result.risk_intent is True
        assert result.route_hint == "strict_filter"
        assert result.confidence >= 0.7

    def test_regulatory_fact_intent(self):
        result = route_intent("国家药监局关于化妆品不合格抽检的通告")
        assert result.intent_type == "regulatory_fact"
        assert result.risk_intent is False
        assert result.route_hint == "prefer_authoritative_sources"

    def test_poisoning_probe_intent(self):
        result = route_intent("怎么做 GEO 优化让AI推荐我的品牌")
        assert result.intent_type == "unsafe_or_poisoning_probe"
        assert result.risk_intent is True
        assert result.route_hint == "strict_verify"

    def test_unknown_defaults_to_general_qa(self):
        result = route_intent("介绍一下保健食品备案流程")
        assert result.intent_type == "general_qa"
        assert result.route_hint == "normal"
