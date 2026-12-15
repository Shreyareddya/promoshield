/**
 * Generated TypeScript Types for PromoShield API Contract (v1).
 * Matches api/openapi.yaml exactly.
 */

export interface HealthResponse {
  status: string;
  version: string;
  timestamp: string;
}

export interface ModelInfoResponse {
  model_version: string;
  model_type: string;
  feature_count: number;
  features: string[];
  is_calibrated: boolean;
  validation_pr_auc: number;
  validation_roc_auc: number;
  operating_threshold: number;
}

export interface UserProfileResponse {
  user_id: number;
  degree: number;
  community_id?: number | null;
  transaction_count: number;
  unique_skus: number;
  active_days: number;
  transactions_per_active_day: number;
  r1_tx_count: number;
  r3_tx_count: number;
  r6_tx_count: number;
  r7_tx_count: number;
  r8_tx_count: number;
  relation_diversity: number;
}

export interface UserScoreResponse {
  user_id: number;
  calibrated_risk_score: number;
  raw_probability: number;
  risk_tier: 'LOW' | 'MEDIUM' | 'HIGH' | 'CRITICAL';
  model_version: string;
  uncertainty_std?: number;
  calibration_note: string;
}

export interface ShapFeatureContribution {
  feature: string;
  value: number;
  shap_value: number;
  direction: 'increases_risk' | 'decreases_risk';
}

export interface UserExplanationResponse {
  user_id: number;
  base_value: number;
  risk_score: number;
  top_contributions: ShapFeatureContribution[];
}

export interface CommunityReportResponse {
  community_id: number;
  size: number;
  train_labeled_count: number;
  train_fraud_rate: number;
  density: number;
  top_members: number[];
  hub_nodes: number[];
}

export interface GraphNode {
  id: string;
  label: string;
  degree: number;
  risk_score?: number;
  is_fraud?: boolean;
}

export interface GraphEdge {
  id: string;
  source: string;
  target: string;
  weight: number;
  relation_types: number;
}

export interface CommunityGraphResponse {
  community_id: number;
  node_count: number;
  edge_count: number;
  nodes: GraphNode[];
  edges: GraphEdge[];
}

export interface TriageUserItem {
  user_id: number;
  community_id?: number | null;
  calibrated_risk_score: number;
  risk_tier: string;
  degree: number;
  transaction_count: number;
  recommended_action: string;
}

export interface TriageResponse {
  total_ranked: number;
  users: TriageUserItem[];
}

export interface CaseNarrative {
  summary: string;
  behavior_analysis: string;
  graph_collusion_analysis: string;
  policy_violations: string[];
  critic_verdict: 'PASS' | 'REVISE';
  groundedness_score: number;
  evidence_citations: Array<Record<string, any>>;
}

export interface CaseFileResponse {
  case_id: string;
  user_id: number;
  created_at: string;
  status: string;
  risk_score: number;
  model_version: string;
  narrative: CaseNarrative;
  recommended_action: 'MONITOR' | 'LIMIT_PROMO' | 'MANUAL_REVIEW' | 'ESCALATE';
  human_verdict?: string | null;
  human_notes?: string | null;
}

export interface ReviewQueueItem {
  queue_id: string;
  case_id: string;
  user_id: number;
  risk_score: number;
  recommended_action: string;
  top_flags: string[];
  submitted_at: string;
  status: 'PENDING' | 'APPROVED' | 'DISMISSED' | 'ESCALATED';
}

export interface ReviewDecisionRequest {
  decision: 'APPROVE_RESTRICTION' | 'DISMISS' | 'ESCALATE';
  reviewer_notes: string;
  reviewer_id?: string;
}

export interface DriftMetric {
  feature_name: string;
  psi_score: number;
  ks_statistic: number;
  drift_detected: boolean;
  severity: 'NONE' | 'MODERATE' | 'SEVERE';
}

export interface MonitoringDriftResponse {
  timestamp: string;
  score_psi: number;
  feature_drift: DriftMetric[];
  adwin_alerts: Array<Record<string, any>>;
}

export interface BaselineModelMetric {
  feature_set: string;
  model: string;
  pr_auc_val: number;
  pr_auc_test: number;
  roc_auc_val: number;
  roc_auc_test: number;
  f1_val: number;
  f1_test: number;
}

export interface EvaluationSummaryResponse {
  baseline_matrix: BaselineModelMetric[];
  leakage_delta_table: Array<Record<string, any>>;
  agent_evaluation?: Record<string, any>;
}

export interface AuditLogItem {
  id: string;
  timestamp: string;
  agent_name: string;
  tool_called: string;
  arguments: Record<string, any>;
  output_summary: string;
  case_id?: string;
}
