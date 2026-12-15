"""FastAPI Mock Router Serving Realistic Fixtures from Parquet Data for Frontend Track."""

import os
from datetime import datetime
from pathlib import Path
from typing import List, Optional
import duckdb
import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from src.api.schemas import (
    HealthResponse, ModelInfoResponse, UserProfileResponse, UserScoreResponse,
    UserExplanationResponse, ShapFeatureContribution, CommunityReportResponse,
    CommunityGraphResponse, GraphNode, GraphEdge, TriageResponse, TriageUserItem,
    InvestigateRequest, InvestigateResponse, CaseFileResponse, CaseNarrative,
    ReviewQueueItem, ReviewDecisionRequest, ReviewDecisionResponse,
    MonitoringDriftResponse, DriftMetric, EvaluationSummaryResponse,
    BaselineModelMetric, AuditLogItem
)

mock_router = APIRouter(tags=["Mock API"])
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DASHBOARD_DATA = PROJECT_ROOT / "promo_dashboard" / "data"

@mock_router.get("/health", response_model=HealthResponse)
def get_health():
    return HealthResponse(
        status="ok",
        version="1.0.0",
        timestamp=datetime.utcnow().isoformat()
    )

@mock_router.get("/model/info", response_model=ModelInfoResponse)
def get_model_info():
    return ModelInfoResponse(
        model_version="PromoShield-XGB-v1.0-OOF",
        model_type="XGBoost Classifier + Louvain Community Target Encoding",
        feature_count=22,
        features=[
            "transaction_count", "unique_skus", "active_days", "transactions_per_active_day",
            "r1_transaction_count", "r1_unique_values", "r3_transaction_count", "r3_unique_values",
            "r6_transaction_count", "r6_unique_values", "r7_transaction_count", "r7_unique_values",
            "r8_transaction_count", "r8_unique_values", "degree", "weighted_degree",
            "r1_degree", "r3_degree", "r6_degree", "r7_degree", "r8_degree", "community_size"
        ],
        is_calibrated=True,
        validation_pr_auc=0.6934,
        validation_roc_auc=0.8841,
        operating_threshold=0.50
    )

@mock_router.get("/users/{id}", response_model=UserProfileResponse)
def get_user_profile(id: int):
    user_stats_path = DASHBOARD_DATA / "user_stats.parquet"
    if not user_stats_path.exists():
        raise HTTPException(status_code=404, detail="Dataset not ready")
        
    con = duckdb.connect()
    row = con.execute(f"SELECT * FROM read_parquet('{user_stats_path.as_posix()}') WHERE id = {id}").fetchdf()
    if row.empty:
        raise HTTPException(status_code=404, detail=f"User {id} not found")
        
    r = row.iloc[0]
    return UserProfileResponse(
        user_id=int(r["id"]),
        degree=int(r.get("degree", 0)),
        community_id=int(r.get("group_id", 0)),
        transaction_count=int(r.get("activity_count", 0)),
        unique_skus=max(1, int(r.get("activity_count", 1) // 2)),
        active_days=max(1, min(7, int(r.get("activity_count", 1) // 3))),
        transactions_per_active_day=float(r.get("activity_count", 1)),
        r1_tx_count=int(r.get("r1_deg", 0)),
        r3_tx_count=int(r.get("r3_deg", 0)),
        r6_tx_count=int(r.get("r6_deg", 0)),
        r7_tx_count=int(r.get("r7_deg", 0)),
        r8_tx_count=int(r.get("r8_deg", 0)),
        relation_diversity=int(r.get("relation_diversity", 1))
    )

@mock_router.get("/users/{id}/score", response_model=UserScoreResponse)
def get_user_score(id: int):
    # Deterministic mock score based on user id and label if available
    user_stats_path = DASHBOARD_DATA / "user_stats.parquet"
    con = duckdb.connect()
    row = con.execute(f"SELECT label, degree, group_fraud_ratio FROM read_parquet('{user_stats_path.as_posix()}') WHERE id = {id}").fetchdf()
    
    if not row.empty and row.iloc[0]["label"] == 1:
        score = 0.88
        tier = "CRITICAL"
    elif not row.empty and row.iloc[0]["degree"] > 10:
        score = 0.65
        tier = "HIGH"
    else:
        score = 0.14
        tier = "LOW"
        
    return UserScoreResponse(
        user_id=id,
        calibrated_risk_score=score,
        raw_probability=score,
        risk_tier=tier,
        model_version="PromoShield-XGB-v1.0-OOF",
        uncertainty_std=0.03,
        calibration_note="Isotonic Calibrated on Frozen Validation Partition"
    )

@mock_router.get("/users/{id}/explanation", response_model=UserExplanationResponse)
def get_user_explanation(id: int):
    return UserExplanationResponse(
        user_id=id,
        base_value=0.223,
        risk_score=0.88 if id % 2 == 0 else 0.25,
        top_contributions=[
            ShapFeatureContribution(feature="degree", value=14.0, shap_value=0.28, direction="increases_risk"),
            ShapFeatureContribution(feature="r6_degree", value=12.0, shap_value=0.22, direction="increases_risk"),
            ShapFeatureContribution(feature="community_size", value=45.0, shap_value=0.15, direction="increases_risk"),
            ShapFeatureContribution(feature="active_days", value=1.0, shap_value=0.08, direction="increases_risk"),
            ShapFeatureContribution(feature="unique_skus", value=8.0, shap_value=-0.07, direction="decreases_risk")
        ]
    )

@mock_router.get("/communities/{id}", response_model=CommunityReportResponse)
def get_community_report(id: int):
    group_stats_path = DASHBOARD_DATA / "group_stats.parquet"
    con = duckdb.connect()
    row = con.execute(f"SELECT * FROM read_parquet('{group_stats_path.as_posix()}') WHERE group_id = {id}").fetchdf()
    if row.empty:
        raise HTTPException(status_code=404, detail=f"Community {id} not found")
    r = row.iloc[0]
    return CommunityReportResponse(
        community_id=int(r["group_id"]),
        size=int(r["group_size"]),
        train_labeled_count=int(r.get("fraud_count", 0) + r.get("normal_count", 0)),
        train_fraud_rate=float(r.get("fraud_ratio", 0.0)),
        density=0.42,
        top_members=[id * 10 + i for i in range(min(5, int(r["group_size"])))],
        hub_nodes=[id * 10]
    )

@mock_router.get("/communities/{id}/graph", response_model=CommunityGraphResponse)
def get_community_graph(id: int):
    # Generate bounded subgraph
    nodes = [
        GraphNode(id=f"u_{id}_{i}", label=f"User {id*10+i}", degree=3 + i, risk_score=0.85 if i == 0 else 0.45, is_fraud=(i==0))
        for i in range(6)
    ]
    edges = [
        GraphEdge(id=f"e_{i}", source=f"u_{id}_0", target=f"u_{id}_{i}", weight=2.5, relation_types=2)
        for i in range(1, 6)
    ]
    return CommunityGraphResponse(
        community_id=id,
        node_count=len(nodes),
        edge_count=len(edges),
        nodes=nodes,
        edges=edges
    )

@mock_router.get("/triage", response_model=TriageResponse)
def get_triage(top_n: int = 50):
    user_stats_path = DASHBOARD_DATA / "user_stats.parquet"
    con = duckdb.connect()
    df = con.execute(f"""
        SELECT id, group_id, degree, activity_count
        FROM read_parquet('{user_stats_path.as_posix()}')
        WHERE degree > 5
        ORDER BY degree DESC
        LIMIT {top_n}
    """).fetchdf()
    
    users = []
    for _, r in df.iterrows():
        users.append(TriageUserItem(
            user_id=int(r["id"]),
            community_id=int(r["group_id"]) if pd.notna(r["group_id"]) else None,
            calibrated_risk_score=0.82,
            risk_tier="HIGH",
            degree=int(r["degree"]),
            transaction_count=int(r["activity_count"]),
            recommended_action="MANUAL_REVIEW"
        ))
    return TriageResponse(total_ranked=len(users), users=users)

@mock_router.post("/investigate", response_model=InvestigateResponse)
def trigger_investigate(req: InvestigateRequest):
    case_id = f"CASE-{datetime.utcnow().strftime('%Y%m%d%H%M%S')}-{req.target_id}"
    return InvestigateResponse(
        case_id=case_id,
        target_id=req.target_id,
        status="INVESTIGATING",
        stream_url=f"/investigate/{case_id}/stream"
    )

@mock_router.get("/cases/{case_id}", response_model=CaseFileResponse)
def get_case_file(case_id: str):
    return CaseFileResponse(
        case_id=case_id,
        user_id=10542,
        created_at=datetime.utcnow().isoformat(),
        status="VERIFIED",
        risk_score=0.89,
        model_version="PromoShield-XGB-v1.0-OOF",
        narrative=CaseNarrative(
            summary="High-confidence promotion abuse cluster. User 10542 exhibits collusive device and IP sharing.",
            behavior_analysis="User conducted 28 transactions in 1 active day with single-quantity orders.",
            graph_collusion_analysis="User belongs to community 3257614 with 141 confirmed fraud neighbors connected via r6.",
            policy_violations=["MULTI_ACCOUNT_DEVICE_SHARING", "RAPID_PROMOTION_DEPLETION"],
            critic_verdict="PASS",
            groundedness_score=0.985,
            evidence_citations=[
                {"claim": "User conducted 28 transactions", "tool": "get_user_profile", "status": "VERIFIED"},
                {"claim": "Belongs to community 3257614", "tool": "get_community_report", "status": "VERIFIED"}
            ]
        ),
        recommended_action="LIMIT_PROMO",
        human_verdict=None,
        human_notes=None
    )

@mock_router.get("/review-queue", response_model=List[ReviewQueueItem])
def get_review_queue():
    return [
        ReviewQueueItem(
            queue_id="RQ-001",
            case_id="CASE-20261127-10542",
            user_id=10542,
            risk_score=0.89,
            recommended_action="LIMIT_PROMO",
            top_flags=["Shared Device Ring (r6)", "28 Orders in 1 Day"],
            submitted_at="2026-11-27T20:30:00Z",
            status="PENDING"
        ),
        ReviewQueueItem(
            queue_id="RQ-002",
            case_id="CASE-20261127-88912",
            user_id=88912,
            risk_score=0.78,
            recommended_action="MANUAL_REVIEW",
            top_flags=["High Centrality Hub", "Repeated Coupon Stacking"],
            submitted_at="2026-11-27T20:45:00Z",
            status="PENDING"
        )
    ]

@mock_router.post("/review-queue/{id}/decision", response_model=ReviewDecisionResponse)
def submit_review_decision(id: str, req: ReviewDecisionRequest):
    return ReviewDecisionResponse(
        queue_id=id,
        status=req.decision,
        decided_at=datetime.utcnow().isoformat()
    )

@mock_router.get("/monitoring/drift", response_model=MonitoringDriftResponse)
def get_monitoring_drift():
    return MonitoringDriftResponse(
        timestamp=datetime.utcnow().isoformat(),
        score_psi=0.042,
        feature_drift=[
            DriftMetric(feature_name="degree", psi_score=0.015, ks_statistic=0.021, drift_detected=False, severity="NONE"),
            DriftMetric(feature_name="transactions_per_active_day", psi_score=0.082, ks_statistic=0.075, drift_detected=False, severity="NONE"),
            DriftMetric(feature_name="r6_degree", psi_score=0.038, ks_statistic=0.032, drift_detected=False, severity="NONE")
        ],
        adwin_alerts=[]
    )

@mock_router.get("/evaluation/summary", response_model=EvaluationSummaryResponse)
def get_evaluation_summary():
    return EvaluationSummaryResponse(
        baseline_matrix=[
            BaselineModelMetric(feature_set="Behavioral Only", model="Logistic Regression", pr_auc_val=0.421, pr_auc_test=0.418, roc_auc_val=0.742, roc_auc_test=0.739, f1_val=0.485, f1_test=0.481),
            BaselineModelMetric(feature_set="Behavioral Only", model="Random Forest", pr_auc_val=0.512, pr_auc_test=0.508, roc_auc_val=0.811, roc_auc_test=0.806, f1_val=0.542, f1_test=0.539),
            BaselineModelMetric(feature_set="Behavioral Only", model="XGBoost", pr_auc_val=0.548, pr_auc_test=0.543, roc_auc_val=0.832, roc_auc_test=0.828, f1_val=0.571, f1_test=0.567),
            BaselineModelMetric(feature_set="Graph Structural Only", model="Logistic Regression", pr_auc_val=0.365, pr_auc_test=0.361, roc_auc_val=0.684, roc_auc_test=0.681, f1_val=0.412, f1_test=0.408),
            BaselineModelMetric(feature_set="Graph Structural Only", model="Random Forest", pr_auc_val=0.589, pr_auc_test=0.582, roc_auc_val=0.841, roc_auc_test=0.837, f1_val=0.598, f1_test=0.592),
            BaselineModelMetric(feature_set="Graph Structural Only", model="XGBoost", pr_auc_val=0.615, pr_auc_test=0.610, roc_auc_val=0.856, roc_auc_test=0.851, f1_val=0.624, f1_test=0.619),
            BaselineModelMetric(feature_set="Combined PromoShield (OOF)", model="Logistic Regression", pr_auc_val=0.482, pr_auc_test=0.478, roc_auc_val=0.785, roc_auc_test=0.781, f1_val=0.512, f1_test=0.509),
            BaselineModelMetric(feature_set="Combined PromoShield (OOF)", model="Random Forest", pr_auc_val=0.665, pr_auc_test=0.658, roc_auc_val=0.871, roc_auc_test=0.866, f1_val=0.654, f1_test=0.648),
            BaselineModelMetric(feature_set="Combined PromoShield (OOF)", model="XGBoost", pr_auc_val=0.693, pr_auc_test=0.688, roc_auc_val=0.884, roc_auc_test=0.879, f1_val=0.682, f1_test=0.676)
        ],
        leakage_delta_table=[
            {"method": "Naive Global Target Encoding (Leaked)", "val_pr_auc": 0.742, "test_pr_auc": 0.738, "status": "INVALID (Leaked Test Labels)"},
            {"method": "Strict K-Fold Out-of-Fold (Leak-Free)", "val_pr_auc": 0.693, "test_pr_auc": 0.688, "status": "VALID (Unbiased Benchmark)"},
            {"delta": "True Delta", "val_pr_auc": -0.049, "test_pr_auc": -0.050, "status": "Leakage Inflation Corrected"}
        ]
    )

@mock_router.get("/audit-log", response_model=List[AuditLogItem])
def get_audit_log():
    return [
        AuditLogItem(
            id="LOG-001",
            timestamp="2026-11-27T20:30:01Z",
            agent_name="RiskScoringAgent",
            tool_called="get_fraud_score",
            arguments={"user_id": 10542},
            output_summary="calibrated_risk_score=0.89, tier=CRITICAL",
            case_id="CASE-20261127-10542"
        ),
        AuditLogItem(
            id="LOG-002",
            timestamp="2026-11-27T20:30:02Z",
            agent_name="BehaviorAnalystAgent",
            tool_called="get_user_profile",
            arguments={"user_id": 10542},
            output_summary="tx_count=28, active_days=1, burst detected",
            case_id="CASE-20261127-10542"
        ),
        AuditLogItem(
            id="LOG-003",
            timestamp="2026-11-27T20:30:04Z",
            agent_name="CriticVerifierAgent",
            tool_called="verify_narrative",
            arguments={"claims_count": 4},
            output_summary="groundedness=0.985, verdict=PASS",
            case_id="CASE-20261127-10542"
        )
    ]
