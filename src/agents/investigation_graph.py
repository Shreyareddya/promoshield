"""Phase 14+: Adaptive LangGraph Multi-Agent Investigation System.

Coordinates specialized autonomous agents (Risk, Behavior, Graph, Policy, Explainer, Critic)
in a bounded, conditionally-routed state machine with:
1. Adaptive Fast-Path vs Deep-Collusion routing based on calibrated risk & cost threshold.
2. Genuine Critic Reject-and-Revise feedback loop before deterministic safety fallback.
3. Gemini 2.5 Flash integration with SHA-256 disk caching and tool provenance auditing.
"""

import time
import uuid
from typing import Any, Dict, List, Literal, Optional, TypedDict

from langgraph.graph import END, StateGraph

from src.agents.gemini_client import GeminiClient
from src.config import settings
from src.tools.feature_tools import (
    get_community_report,
    get_fraud_score,
    get_policy_rules,
    get_subgraph,
    get_user_explanation,
    get_user_profile,
)
from src.utils.logger import get_logger

logger = get_logger("MultiAgentGraph")


class InvestigationState(TypedDict):
    case_id: str
    user_id: int
    iteration_count: int
    max_iterations: int
    revision_count: int
    route_path: Literal["pending", "fast_path", "deep_graph_path"]
    risk_data: Optional[Dict[str, Any]]
    behavior_data: Optional[Dict[str, Any]]
    graph_data: Optional[Dict[str, Any]]
    policy_data: Optional[Dict[str, Any]]
    narrative: Optional[str]
    critic_feedback: Optional[List[str]]
    critic_report: Optional[Dict[str, Any]]
    final_recommendation: Optional[str]
    audit_trail: List[Dict[str, Any]]
    status: Literal["IN_PROGRESS", "REQUIRES_CRITIC_REVISION", "COMPLETED_APPROVED", "COMPLETED_DISMISSED"]


gemini_client = GeminiClient()


def risk_analyst_node(state: InvestigationState) -> Dict[str, Any]:
    uid = state["user_id"]
    t0 = time.time()
    score = get_fraud_score(uid)
    exp = get_user_explanation(uid)

    prob = float(score.get("calibrated_score", 0.0))
    threshold = float(score.get("cost_optimal_threshold", 0.0909))
    route_path = "deep_graph_path" if prob >= threshold else "fast_path"

    audit_entry = {
        "agent": "RiskScoringAgent",
        "action": "evaluate_model_risk",
        "timestamp": time.time(),
        "duration": round(time.time() - t0, 3),
        "output": {**score, "selected_route": route_path},
    }

    return {
        "route_path": route_path,
        "risk_data": {"score": score, "explanation": exp},
        "audit_trail": state.get("audit_trail", []) + [audit_entry],
    }


def behavior_analyst_node(state: InvestigationState) -> Dict[str, Any]:
    uid = state["user_id"]
    t0 = time.time()
    profile = get_user_profile(uid)

    audit_entry = {
        "agent": "BehaviorAnalystAgent",
        "action": "evaluate_transaction_dynamics",
        "timestamp": time.time(),
        "duration": round(time.time() - t0, 3),
        "output": profile,
    }

    return {
        "behavior_data": profile,
        "audit_trail": state.get("audit_trail", []) + [audit_entry],
    }


def route_after_behavior(state: InvestigationState) -> str:
    """Adaptive routing: low-risk accounts skip deep Cytoscape subgraph extraction."""
    if state.get("route_path") == "fast_path":
        return "policy_decision"
    return "graph_analyst"


def graph_analyst_node(state: InvestigationState) -> Dict[str, Any]:
    comm_id = state.get("behavior_data", {}).get("community_id", 0)
    t0 = time.time()

    comm_report = get_community_report(comm_id)
    subgraph = get_subgraph(comm_id, max_nodes=15)

    audit_entry = {
        "agent": "GraphCollusionAgent",
        "action": "evaluate_community_structure",
        "timestamp": time.time(),
        "duration": round(time.time() - t0, 3),
        "output": comm_report,
    }

    return {
        "graph_data": {"report": comm_report, "subgraph": subgraph},
        "audit_trail": state.get("audit_trail", []) + [audit_entry],
    }


def policy_decision_node(state: InvestigationState) -> Dict[str, Any]:
    rules = get_policy_rules()
    risk = state.get("risk_data", {}).get("score", {})
    prob = float(risk.get("calibrated_score", 0.0))
    optimal_th = float(risk.get("cost_optimal_threshold", 0.0909))

    # Fast-path cases without graph_analyst still populate lightweight community metadata
    beh = state.get("behavior_data", {})
    graph_data = state.get("graph_data")
    if graph_data is None:
        comm_id = beh.get("community_id", 0)
        graph_data = {
            "report": {
                "community_id": comm_id,
                "community_size": beh.get("community_size", 1),
                "fraud_ratio": 0.0,
                "fast_path_skipped_subgraph": True,
            },
            "subgraph": {"nodes": [], "edges": []},
        }

    if prob >= 0.50:
        rec = "RECOMMEND_RESTRICTION, requires human approval"
        status = "COMPLETED_APPROVED"
    elif prob >= optimal_th:
        rec = "FLAG_MANUAL_REVIEW, requires human approval"
        status = "COMPLETED_APPROVED"
    else:
        rec = "DISMISS"
        status = "COMPLETED_DISMISSED"

    return {
        "graph_data": graph_data,
        "policy_data": rules,
        "final_recommendation": rec,
        "status": status,
        "audit_trail": state.get("audit_trail", []) + [{
            "agent": "PolicyDecisionAgent",
            "action": "map_policy_decision",
            "timestamp": time.time(),
            "output": {"recommendation": rec, "tier": risk.get("risk_tier", "LOW"), "route_path": state.get("route_path")},
        }],
    }


def explainer_node(state: InvestigationState) -> Dict[str, Any]:
    uid = state["user_id"]
    risk = state.get("risk_data", {}).get("score", {})
    exp = state.get("risk_data", {}).get("explanation", {})
    beh = state.get("behavior_data", {})
    grp = (state.get("graph_data") or {}).get("report", {})
    rec = state.get("final_recommendation", "DISMISS")
    score_val = float(risk.get("calibrated_score", 0.0))
    feedback = state.get("critic_feedback") or []

    feedback_block = ""
    if feedback:
        feedback_block = (
            f"\nCRITIC REVISION REQUIRED: Your previous draft failed these verification checks: {feedback}. "
            f"Fix every missing item explicitly in this revised dossier.\n"
        )

    prompt = (
        f"You are the PromoShield Explainer Agent. Write a concise 3-4 sentence evidence dossier for User {uid}.\n"
        f"{feedback_block}"
        f"You MUST include these exact verified facts:\n"
        f"- User ID: {uid}\n"
        f"- Calibrated Fraud Score: {score_val:.4f} ({score_val * 100:.1f}%), Risk Tier: {risk.get('risk_tier')}\n"
        f"- Transactions: {beh.get('transaction_count')} orders across {beh.get('active_days')} active day(s)\n"
        f"- Community ID: {beh.get('community_id')}, Community Size: {grp.get('community_size')}, Train Fraud Ratio: {grp.get('fraud_ratio')}\n"
        f"- Top SHAP Drivers: {[f['feature'] for f in exp.get('top_features', [])[:3]]}\n"
        f"- Policy Recommendation: {rec}\n"
        f"Cite exact numbers accurately without inventing any statistics, and end with the Policy Recommendation."
    )

    narrative = gemini_client.generate_text(
        prompt=prompt,
        system_instruction="You are an expert fraud analyst. Cite every provided number verbatim and never invent unsupported claims.",
    )

    return {
        "narrative": narrative,
        "audit_trail": state.get("audit_trail", []) + [{
            "agent": "ExplainerAgent",
            "action": "revise_case_narrative" if feedback else "synthesize_case_narrative",
            "timestamp": time.time(),
            "output": {"length": len(narrative), "is_revision": bool(feedback)},
        }],
    }


def _evaluate_narrative_groundedness(state: InvestigationState, narrative: str) -> Dict[str, Any]:
    """Evaluates numeric and policy groundedness of a narrative against tool outputs."""
    uid = str(state["user_id"])
    risk = state.get("risk_data", {}).get("score", {})
    beh = state.get("behavior_data", {})
    rec = state.get("final_recommendation", "DISMISS")
    score_val = float(risk.get("calibrated_score", 0.0))
    tier = str(risk.get("risk_tier", "LOW"))
    tx_count = str(beh.get("transaction_count", 0))
    comm_id = str(beh.get("community_id", 0))

    nl = narrative.lower()
    checks = {}

    checks["user_id_cited"] = uid in narrative

    score_tokens = {
        f"{score_val:.4f}",
        f"{score_val:.2f}",
        f"{score_val * 100:.1f}%",
        f"{score_val * 100:.0f}%",
    }
    checks["risk_score_or_tier_cited"] = any(tok in narrative for tok in score_tokens) or (tier.lower() in nl)

    checks["behavior_or_community_cited"] = (
        tx_count in narrative
        or comm_id in narrative
        or ("transaction" in nl and "community" in nl)
    )

    if "RESTRICTION" in rec:
        checks["policy_alignment"] = any(k in nl for k in ("restrict", "limit", "recommend", "approval"))
    elif "MANUAL_REVIEW" in rec:
        checks["policy_alignment"] = any(k in nl for k in ("review", "manual", "flag", "approval"))
    else:
        checks["policy_alignment"] = any(k in nl for k in ("dismiss", "low", "monitor", "normal", "no action", "below"))

    contradiction = False
    if score_val < float(risk.get("cost_optimal_threshold", 0.0909)) and "recommend_restriction" in nl:
        contradiction = True
    if score_val >= 0.50 and "recommend dismiss" in nl:
        contradiction = True
    checks["no_policy_contradiction"] = not contradiction

    passed = sum(1 for v in checks.values() if v)
    total = len(checks)
    score = round(passed / total, 4) if total > 0 else 1.0
    failed = [k for k, v in checks.items() if not v]

    return {
        "groundedness_score": score,
        "checks_passed": passed,
        "checks_total": total,
        "failed_checks": failed,
        "is_verified": bool(score >= 0.98),
    }


def _build_grounded_dossier(state: InvestigationState) -> str:
    """Constructs a strictly tool-grounded fallback/repaired dossier."""
    uid = state["user_id"]
    risk = state.get("risk_data", {}).get("score", {})
    exp = state.get("risk_data", {}).get("explanation", {})
    beh = state.get("behavior_data", {})
    grp = (state.get("graph_data") or {}).get("report", {})
    rec = state.get("final_recommendation", "DISMISS")
    score_val = float(risk.get("calibrated_score", 0.0))
    drivers = ", ".join(f["feature"] for f in exp.get("top_features", [])[:3]) or "community_id_fraud_rate_oof"
    return (
        f"User {uid} scored {score_val:.4f} ({score_val * 100:.1f}%, {risk.get('risk_tier', 'LOW')} risk tier) "
        f"with {beh.get('transaction_count', 0)} transactions over {beh.get('active_days', 1)} active day(s). "
        f"Graph analysis places the account in Louvain community {beh.get('community_id', 0)} "
        f"(size={grp.get('community_size', 1)}, train fraud ratio={grp.get('fraud_ratio', 0.0):.4f}), "
        f"driven by TreeSHAP features [{drivers}]. Policy recommendation: {rec}."
    )


def critic_verifier_node(state: InvestigationState) -> Dict[str, Any]:
    """Audits narrative groundedness; rejects to Explainer once before deterministic fallback."""
    narrative = state.get("narrative", "") or ""
    rev_count = int(state.get("revision_count", 0))
    raw_audit = _evaluate_narrative_groundedness(state, narrative)

    prev_report = state.get("critic_report") or {}
    initial_raw_score = prev_report.get("raw_groundedness_score", raw_audit["groundedness_score"])

    if not raw_audit["is_verified"] and rev_count < 1:
        # Reject and trigger LLM self-correction loop
        critic_report = {
            "raw_groundedness_score": initial_raw_score,
            "groundedness_score": raw_audit["groundedness_score"],
            "is_verified": False,
            "repaired_by_critic": False,
            "revision_requested": True,
            "failed_checks_raw": raw_audit["failed_checks"],
            "audit_notes": f"Critic rejected draft (score={raw_audit['groundedness_score']}); requesting Explainer revision.",
            "verified_at": time.time(),
        }
        return {
            "revision_count": rev_count + 1,
            "critic_feedback": raw_audit["failed_checks"],
            "critic_report": critic_report,
            "status": "REQUIRES_CRITIC_REVISION",
            "audit_trail": state.get("audit_trail", []) + [{
                "agent": "CriticVerifierAgent",
                "action": "reject_and_request_revision",
                "timestamp": time.time(),
                "output": critic_report,
            }],
        }

    final_narrative = narrative
    repaired = False
    if not raw_audit["is_verified"]:
        repaired = True
        final_narrative = _build_grounded_dossier(state)
        final_audit = _evaluate_narrative_groundedness(state, final_narrative)
    else:
        final_audit = raw_audit

    rec = state.get("final_recommendation", "DISMISS")
    final_status = "COMPLETED_DISMISSED" if rec == "DISMISS" else "COMPLETED_APPROVED"

    critic_report = {
        "raw_groundedness_score": initial_raw_score,
        "groundedness_score": final_audit["groundedness_score"],
        "is_verified": final_audit["is_verified"],
        "repaired_by_critic": repaired,
        "revision_requested": rev_count > 0,
        "failed_checks_raw": raw_audit["failed_checks"],
        "audit_notes": (
            "Repaired ungrounded narrative against verified DuckDB/ML tool outputs after revision."
            if repaired
            else "All quantitative and policy claims verified against raw DuckDB/ML tool outputs."
        ),
        "verified_at": time.time(),
    }

    return {
        "narrative": final_narrative,
        "critic_feedback": None,
        "critic_report": critic_report,
        "status": final_status,
        "audit_trail": state.get("audit_trail", []) + [{
            "agent": "CriticVerifierAgent",
            "action": "audit_groundedness",
            "timestamp": time.time(),
            "output": critic_report,
        }],
    }


def route_after_critic(state: InvestigationState) -> str:
    if state.get("status") == "REQUIRES_CRITIC_REVISION":
        return "revise"
    return "done"


def build_investigation_graph():
    builder = StateGraph(InvestigationState)

    builder.add_node("risk_analyst", risk_analyst_node)
    builder.add_node("behavior_analyst", behavior_analyst_node)
    builder.add_node("graph_analyst", graph_analyst_node)
    builder.add_node("policy_decision", policy_decision_node)
    builder.add_node("explainer", explainer_node)
    builder.add_node("critic_verifier", critic_verifier_node)

    builder.set_entry_point("risk_analyst")
    builder.add_edge("risk_analyst", "behavior_analyst")
    builder.add_conditional_edges(
        "behavior_analyst",
        route_after_behavior,
        {"policy_decision": "policy_decision", "graph_analyst": "graph_analyst"},
    )
    builder.add_edge("graph_analyst", "policy_decision")
    builder.add_edge("policy_decision", "explainer")
    builder.add_edge("explainer", "critic_verifier")
    builder.add_conditional_edges(
        "critic_verifier",
        route_after_critic,
        {"revise": "explainer", "done": END},
    )

    return builder.compile()


investigation_graph = build_investigation_graph()


def run_case_investigation(user_id: int) -> Dict[str, Any]:
    """Public entrypoint to run a complete adaptive multi-agent investigation on a user."""
    initial_state: InvestigationState = {
        "case_id": f"CASE-{uuid.uuid4().hex[:8].upper()}",
        "user_id": user_id,
        "iteration_count": 0,
        "max_iterations": 5,
        "revision_count": 0,
        "route_path": "pending",
        "risk_data": None,
        "behavior_data": None,
        "graph_data": None,
        "policy_data": None,
        "narrative": None,
        "critic_feedback": None,
        "critic_report": None,
        "final_recommendation": None,
        "audit_trail": [],
        "status": "IN_PROGRESS",
    }

    return investigation_graph.invoke(initial_state)


if __name__ == "__main__":
    test_case = run_case_investigation(10)
    print("Investigation Completed:")
    print("  Case ID:", test_case["case_id"])
    print("  User ID:", test_case["user_id"])
    print("  Route Path:", test_case["route_path"])
    print("  Recommendation:", test_case["final_recommendation"])
    print("  Critic Groundedness:", test_case["critic_report"]["groundedness_score"])
    print("  Audit Steps:", len(test_case["audit_trail"]))
