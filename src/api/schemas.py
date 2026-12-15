"""Pydantic V2 Schemas for PromoShield REST API & Contract-First Interfaces."""

from typing import List, Dict, Any, Optional, Literal
from pydantic import BaseModel, Field

class HealthResponse(BaseModel):
    status: str = "ok"
    version: str = "1.0.0"
    timestamp: str

class ModelInfoResponse(BaseModel):
    model_version: str
    model_type: str
    feature_count: int
    features: List[str]
    is_calibrated: bool
    validation_pr_auc: float
    validation_roc_auc: float
    operating_threshold: float

class UserProfileResponse(BaseModel):
    user_id: int
    degree: int
    community_id: Optional[int] = None
    transaction_count: int
    unique_skus: int
    active_days: int
    transactions_per_active_day: float
    r1_tx_count: int
    r3_tx_count: int
    r6_tx_count: int
    r7_tx_count: int
    r8_tx_count: int
    relation_diversity: int

class UserScoreResponse(BaseModel):
    user_id: int
    calibrated_risk_score: float
    raw_probability: float
    risk_tier: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    model_version: str
    uncertainty_std: Optional[float] = 0.05
    calibration_note: str

class ShapFeatureContribution(BaseModel):
    feature: str
    value: float
    shap_value: float
    direction: Literal["increases_risk", "decreases_risk"]

class UserExplanationResponse(BaseModel):
    user_id: int
    base_value: float
    risk_score: float
    top_contributions: List[ShapFeatureContribution]

class CommunityReportResponse(BaseModel):
    community_id: int
    size: int
    train_labeled_count: int
    train_fraud_rate: float
    density: float
    top_members: List[int]
    hub_nodes: List[int]

class GraphNode(BaseModel):
    id: str
    label: str
    degree: int
    risk_score: Optional[float] = None
    is_fraud: Optional[bool] = None

class GraphEdge(BaseModel):
    id: str
    source: str
    target: str
    weight: float
    relation_types: int

class CommunityGraphResponse(BaseModel):
    community_id: int
    node_count: int
    edge_count: int
    nodes: List[GraphNode]
    edges: List[GraphEdge]

class TriageUserItem(BaseModel):
    user_id: int
    community_id: Optional[int]
    calibrated_risk_score: float
    risk_tier: str
    degree: int
    transaction_count: int
    recommended_action: str

class TriageResponse(BaseModel):
    total_ranked: int
    users: List[TriageUserItem]

class InvestigateRequest(BaseModel):
    target_type: Literal["user", "community"]
    target_id: int
    priority: Literal["normal", "high", "urgent"] = "normal"

class InvestigateResponse(BaseModel):
    case_id: str
    target_id: int
    status: str = "QUEUED"
    stream_url: str

class CaseNarrative(BaseModel):
    summary: str
    behavior_analysis: str
    graph_collusion_analysis: str
    policy_violations: List[str]
    critic_verdict: Literal["PASS", "REVISE"]
    groundedness_score: float
    evidence_citations: List[Dict[str, Any]]

class CaseFileResponse(BaseModel):
    case_id: str
    user_id: int
    created_at: str
    status: str
    risk_score: float
    model_version: str
    narrative: CaseNarrative
    recommended_action: Literal["MONITOR", "LIMIT_PROMO", "MANUAL_REVIEW", "ESCALATE"]
    human_verdict: Optional[str] = None
    human_notes: Optional[str] = None

class ReviewQueueItem(BaseModel):
    queue_id: str
    case_id: str
    user_id: int
    risk_score: float
    recommended_action: str
    top_flags: List[str]
    submitted_at: str
    status: Literal["PENDING", "APPROVED", "DISMISSED", "ESCALATED"]

class ReviewDecisionRequest(BaseModel):
    decision: Literal["APPROVE_RESTRICTION", "DISMISS", "ESCALATE"]
    reviewer_notes: str
    reviewer_id: str = "analyst_1"

class ReviewDecisionResponse(BaseModel):
    queue_id: str
    status: str
    decided_at: str

class DriftMetric(BaseModel):
    feature_name: str
    psi_score: float
    ks_statistic: float
    drift_detected: bool
    severity: Literal["NONE", "MODERATE", "SEVERE"]

class MonitoringDriftResponse(BaseModel):
    timestamp: str
    score_psi: float
    feature_drift: List[DriftMetric]
    adwin_alerts: List[Dict[str, Any]]

class BaselineModelMetric(BaseModel):
    feature_set: str
    model: str
    pr_auc_val: float
    pr_auc_test: float
    roc_auc_val: float
    roc_auc_test: float
    f1_val: float
    f1_test: float

class EvaluationSummaryResponse(BaseModel):
    baseline_matrix: List[BaselineModelMetric]
    leakage_delta_table: List[Dict[str, Any]]
    agent_evaluation: Optional[Dict[str, Any]] = None

class AuditLogItem(BaseModel):
    id: str
    timestamp: str
    agent_name: str
    tool_called: str
    arguments: Dict[str, Any]
    output_summary: str
    case_id: Optional[str] = None
