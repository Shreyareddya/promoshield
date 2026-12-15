"""Unit tests for adaptive LangGraph routing and Critic reject-and-revise feedback loop."""

import src.agents.investigation_graph as ig


def test_adaptive_fast_path_skips_graph_analyst(monkeypatch):
    calls = []

    monkeypatch.setattr(ig, "get_fraud_score", lambda uid: {"user_id": uid, "calibrated_score": 0.02, "risk_tier": "LOW", "cost_optimal_threshold": 0.0909})
    monkeypatch.setattr(ig, "get_user_explanation", lambda uid: {"top_features": [{"feature": "degree"}]})
    monkeypatch.setattr(ig, "get_user_profile", lambda uid: {"user_id": uid, "transaction_count": 2, "active_days": 1, "community_id": 101, "community_size": 3, "degree": 1})
    monkeypatch.setattr(ig, "get_community_report", lambda cid: calls.append("graph") or {"community_id": cid, "community_size": 3, "fraud_ratio": 0.0})
    monkeypatch.setattr(ig, "get_subgraph", lambda cid, max_nodes=15: calls.append("subgraph") or {"nodes": [], "edges": []})
    monkeypatch.setattr(ig, "get_policy_rules", lambda: {"restriction": 0.5})
    monkeypatch.setattr(
        ig.gemini_client,
        "generate_text",
        lambda prompt, system_instruction="", temperature=0.2: "User 77 scored 0.0200 (LOW) with 2 transactions in community 101; DISMISS.",
    )

    res = ig.run_case_investigation(77)
    assert res["route_path"] == "fast_path"
    assert calls == [], "Fast-path LOW risk should skip deep graph/subgraph calls"
    assert res["final_recommendation"] == "DISMISS"
    assert res["critic_report"]["is_verified"] is True


def test_deep_graph_path_and_critic_revision_loop(monkeypatch):
    calls = []
    draft_counter = {"n": 0}

    monkeypatch.setattr(ig, "get_fraud_score", lambda uid: {"user_id": uid, "calibrated_score": 0.85, "risk_tier": "CRITICAL", "cost_optimal_threshold": 0.0909})
    monkeypatch.setattr(ig, "get_user_explanation", lambda uid: {"top_features": [{"feature": "community_id_fraud_rate_oof"}]})
    monkeypatch.setattr(ig, "get_user_profile", lambda uid: {"user_id": uid, "transaction_count": 12, "active_days": 3, "community_id": 555, "community_size": 15, "degree": 9})
    monkeypatch.setattr(ig, "get_community_report", lambda cid: calls.append("graph") or {"community_id": cid, "community_size": 15, "fraud_ratio": 0.8})
    monkeypatch.setattr(ig, "get_subgraph", lambda cid, max_nodes=15: calls.append("subgraph") or {"nodes": [], "edges": []})
    monkeypatch.setattr(ig, "get_policy_rules", lambda: {"restriction": 0.5})

    def _mock_llm(prompt, system_instruction="", temperature=0.2):
        draft_counter["n"] += 1
        if draft_counter["n"] == 1:
            # First draft intentionally omits user ID, score, and policy alignment
            return "Suspicious activity observed in account behavior."
        # Second draft responds to CRITIC REVISION REQUIRED feedback
        assert "CRITIC REVISION REQUIRED" in prompt
        return "User 99 scored 0.8500 (CRITICAL) with 12 transactions in community 555. RECOMMEND_RESTRICTION, requires human approval."

    monkeypatch.setattr(ig.gemini_client, "generate_text", _mock_llm)

    res = ig.run_case_investigation(99)
    assert res["route_path"] == "deep_graph_path"
    assert calls == ["graph", "subgraph"]
    assert draft_counter["n"] == 2
    assert res["revision_count"] == 1
    assert res["critic_report"]["revision_requested"] is True
    assert res["critic_report"]["repaired_by_critic"] is False
    assert res["critic_report"]["raw_groundedness_score"] < 0.98
    assert res["critic_report"]["groundedness_score"] == 1.0
