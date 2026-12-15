"""Test suite for Live PromoShield FastAPI endpoints, SSE streaming, Drift & Review Queue."""

import json
import pytest
from fastapi.testclient import TestClient

from src.api.main import app
import src.api.runtime_store as runtime_store

client = TestClient(app)


def test_health_endpoint():
    res = client.get("/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert "Live" in data["version"]
    assert "timestamp" in data


def test_model_info_endpoint():
    res = client.get("/model/info")
    assert res.status_code == 200
    data = res.json()
    assert data["model_version"] == "PromoShield-Stacking-GNN-v2.0"
    assert data["feature_count"] == 55
    assert data["is_calibrated"] is True
    assert data["operating_threshold"] == pytest.approx(0.0909, abs=1e-4)


def test_user_endpoints_and_treeshap():
    res_prof = client.get("/users/2")
    assert res_prof.status_code == 200
    prof = res_prof.json()
    assert prof["user_id"] == 2
    assert prof["transaction_count"] >= 1

    res_score = client.get("/users/2/score")
    assert res_score.status_code == 200
    score = res_score.json()
    assert 0.0 <= score["calibrated_risk_score"] <= 1.0
    assert score["risk_tier"] in ["LOW", "MEDIUM", "HIGH", "CRITICAL"]

    res_exp = client.get("/users/2/explanation?top_k=5")
    assert res_exp.status_code == 200
    exp = res_exp.json()
    assert exp["user_id"] == 2
    assert len(exp["top_contributions"]) == 5


def test_community_and_graph_endpoints():
    res_rep = client.get("/communities/3257614")
    assert res_rep.status_code == 200
    rep = res_rep.json()
    assert rep["community_id"] == 3257614
    assert rep["size"] > 0

    res_graph = client.get("/communities/3257614/graph?max_nodes=15")
    assert res_graph.status_code == 200
    graph = res_graph.json()
    assert graph["node_count"] > 0
    assert len(graph["nodes"]) == graph["node_count"]


def test_triage_endpoint_from_batch_inference():
    res = client.get("/triage?top_n=10")
    assert res.status_code == 200
    data = res.json()
    assert len(data["users"]) == 10
    assert data["total_ranked"] == 10
    # Sorted descending by calibrated_risk_score
    scores = [u["calibrated_risk_score"] for u in data["users"]]
    assert scores == sorted(scores, reverse=True)


def test_monitoring_drift_endpoint():
    res = client.get("/monitoring/drift")
    assert res.status_code == 200
    data = res.json()
    assert "score_psi" in data
    assert len(data["feature_drift"]) == 22
    assert isinstance(data["adwin_alerts"], list)
    assert len(data["adwin_alerts"]) >= 1


def test_evaluation_summary_endpoint():
    res = client.get("/evaluation/summary")
    assert res.status_code == 200
    data = res.json()
    assert len(data["baseline_matrix"]) == 9
    assert len(data["leakage_delta_table"]) == 3


def test_investigation_sse_review_queue_and_audit_log(tmp_path, monkeypatch):
    # Isolate runtime persistence during test run
    temp_state = tmp_path / "runtime_state.json"
    monkeypatch.setattr(runtime_store, "RUNTIME_STATE_PATH", temp_state)

    # 1. Trigger investigation
    res_inv = client.post("/investigate", json={"target_type": "user", "target_id": 2})
    assert res_inv.status_code == 200
    inv = res_inv.json()
    case_id = inv["case_id"]
    assert inv["stream_url"] == f"/investigate/{case_id}/stream"

    # 2. Stream SSE steps + completion
    events = []
    with client.stream("GET", inv["stream_url"]) as stream_res:
        assert stream_res.status_code == 200
        for line in stream_res.iter_lines():
            if line.startswith("event:"):
                events.append(line.split(":", 1)[1].strip())
    assert events.count("step") >= 6
    assert "complete" in events

    # 3. Verify saved case dossier
    res_case = client.get(f"/cases/{case_id}")
    assert res_case.status_code == 200
    case_data = res_case.json()
    assert case_data["case_id"] == case_id
    assert case_data["narrative"]["critic_verdict"] == "PASS"

    # 4. Verify case was enqueued into review queue & adjudicate
    res_q = client.get("/review-queue")
    assert res_q.status_code == 200
    queue = res_q.json()
    matching = [item for item in queue if item["case_id"] == case_id]
    assert len(matching) == 1
    queue_id = matching[0]["queue_id"]

    res_dec = client.post(
        f"/review-queue/{queue_id}/decision",
        json={"decision": "APPROVE_RESTRICTION", "reviewer_notes": "Verified pytest flow", "reviewer_id": "pytest_analyst"},
    )
    assert res_dec.status_code == 200
    assert res_dec.json()["status"] == "APPROVED"

    # 5. Verify audit log captured steps + decision
    res_logs = client.get("/audit-log")
    assert res_logs.status_code == 200
    logs = res_logs.json()
    assert len(logs) >= 7
    assert any(l["tool_called"] == "submit_review_decision" for l in logs)
