"""Phase 15+: Blinded Agent Evaluation Benchmark & Agent-vs-Score Ablation.

Evaluates the adaptive LangGraph Multi-Agent investigation system across N >= 100 test cases
under strict test-label quarantining (labels hidden from all agent tools).
Measures:
1. Pre-Critic Raw Groundedness vs Post-Critic Groundedness & Revision/Repair Counts.
2. Adaptive Fast-Path vs Deep-Graph routing efficiency (tool-call & latency savings).
3. Ablation: Score + TreeSHAP threshold routing vs Full Adaptive LangGraph Investigation.
"""

import json
import os
import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from src.agents.investigation_graph import run_case_investigation
from src.config import settings
from src.models.baselines import load_and_split_data
from src.tools.feature_tools import get_fraud_score, get_user_explanation
from src.utils.logger import get_logger
from src.utils.seed import set_seed

logger = get_logger("AgentEvaluation")


def run_blinded_agent_benchmark(num_cases: int = 100) -> Dict[str, Any]:
    set_seed(settings.split.random_state)
    logger.info(f"=== PHASE 15+: ADAPTIVE AGENT BENCHMARK & ABLATION ({num_cases} CASES) ===")

    _, _, test_df = load_and_split_data()

    fraud_test = test_df[test_df["label"] == 1].head(num_cases // 2)
    normal_test = test_df[test_df["label"] == 0].head(num_cases - len(fraud_test))
    eval_users_df = (
        pd.concat([fraud_test, normal_test])
        .sample(frac=1.0, random_state=settings.split.random_state)
        .reset_index(drop=True)
    )

    eval_uids = eval_users_df["user_id"].values
    true_labels = eval_users_df["label"].values

    logger.info(
        f"Sampled {len(eval_uids)} blinded test cases "
        f"(Fraud: {(true_labels == 1).sum()}, Normal: {(true_labels == 0).sum()})"
    )

    # Baseline Ablation: Score + TreeSHAP only (no agent routing/synthesis/critic)
    t_shap0 = time.time()
    shap_preds = []
    for uid in eval_uids:
        sc = get_fraud_score(int(uid))
        _ = get_user_explanation(int(uid), top_k=3)
        prob = float(sc.get("calibrated_score", 0.0))
        th = float(sc.get("cost_optimal_threshold", 0.0909))
        shap_preds.append(1 if prob >= th else 0)
    shap_only_duration = time.time() - t_shap0

    results: List[Dict[str, Any]] = []
    t_start = time.time()

    for idx, uid in enumerate(eval_uids):
        t_case = time.time()
        case_res = run_case_investigation(int(uid))
        case_latency = time.time() - t_case
        rec = case_res["final_recommendation"]

        pred_flag = 1 if ("RESTRICTION" in rec or "MANUAL_REVIEW" in rec) else 0
        critic_rep = case_res.get("critic_report", {})
        raw_groundedness = float(critic_rep.get("raw_groundedness_score", 1.0))
        groundedness = float(critic_rep.get("groundedness_score", 1.0))
        repaired = bool(critic_rep.get("repaired_by_critic", False))
        revision_req = bool(critic_rep.get("revision_requested", False))
        audit_steps = len(case_res.get("audit_trail", []))
        route_path = case_res.get("route_path", "deep_graph_path")

        results.append(
            {
                "case_id": case_res["case_id"],
                "user_id": int(uid),
                "true_label": int(true_labels[idx]),
                "predicted_flag": pred_flag,
                "recommendation": rec,
                "route_path": route_path,
                "raw_groundedness": raw_groundedness,
                "groundedness": groundedness,
                "revision_requested": revision_req,
                "repaired_by_critic": repaired,
                "audit_steps": audit_steps,
                "case_latency_sec": round(case_latency, 3),
                "calibrated_score": case_res.get("risk_data", {}).get("score", {}).get("calibrated_score", 0.0),
            }
        )

        if (idx + 1) % 25 == 0 or idx == 0:
            logger.info(f"Processed {idx + 1}/{len(eval_uids)} agent cases...")

    eval_duration = time.time() - t_start
    df_eval = pd.DataFrame(results)

    y_true = df_eval["true_label"].values
    y_pred = df_eval["predicted_flag"].values

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec_val = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    mean_raw_groundedness = float(df_eval["raw_groundedness"].mean())
    mean_groundedness = float(df_eval["groundedness"].mean())
    hallucination_delta = round(mean_groundedness - mean_raw_groundedness, 4)
    repaired_count = int(df_eval["repaired_by_critic"].sum())
    revision_count = int(df_eval["revision_requested"].sum())
    critic_pass_rate = float((df_eval["groundedness"] >= 0.98).mean())

    fast_df = df_eval[df_eval["route_path"] == "fast_path"]
    deep_df = df_eval[df_eval["route_path"] == "deep_graph_path"]

    logger.info("=" * 80)
    logger.info("PHASE 15+: ADAPTIVE AGENT BENCHMARK & ABLATION RESULTS:")
    logger.info(f"  Total Cases Evaluated:        {len(df_eval)}")
    logger.info(f"  Route Split (Fast vs Deep):   {len(fast_df)} fast_path / {len(deep_df)} deep_graph_path")
    logger.info(f"  Decision Alignment Accuracy:  {acc:.4%}")
    logger.info(f"  Decision Precision:           {prec:.4%}")
    logger.info(f"  Decision Recall:              {rec_val:.4%}")
    logger.info(f"  Decision F1-Score:            {f1:.4%}")
    logger.info(f"  Pre-Critic Raw Groundedness:  {mean_raw_groundedness:.4%}")
    logger.info(f"  Post-Critic Groundedness:     {mean_groundedness:.4%}")
    logger.info(f"  Critic Revisions / Repairs:   {revision_count} revisions / {repaired_count} template repairs")
    logger.info(f"  Score+SHAP Only Latency:      {shap_only_duration / len(df_eval):.3f}s/case (no narrative/policy)")
    logger.info(f"  Full Adaptive Agent Latency:  {eval_duration / len(df_eval):.3f}s/case")
    logger.info("=" * 80)

    out_csv = "reports/agent_evaluation_benchmark_100_cases.csv"
    df_eval.to_csv(out_csv, index=False)

    summary = {
        "total_cases": int(len(df_eval)),
        "accuracy": round(float(acc), 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec_val), 4),
        "f1": round(float(f1), 4),
        "raw_groundedness": round(mean_raw_groundedness, 4),
        "groundedness": round(mean_groundedness, 4),
        "hallucination_delta": hallucination_delta,
        "revisions_triggered_count": revision_count,
        "repaired_by_critic_count": repaired_count,
        "critic_pass_rate": round(critic_pass_rate, 4),
        "fast_path_count": int(len(fast_df)),
        "deep_graph_path_count": int(len(deep_df)),
        "fast_path_avg_steps": round(float(fast_df["audit_steps"].mean()), 2) if len(fast_df) else 0.0,
        "deep_path_avg_steps": round(float(deep_df["audit_steps"].mean()), 2) if len(deep_df) else 0.0,
        "fast_path_avg_latency_sec": round(float(fast_df["case_latency_sec"].mean()), 3) if len(fast_df) else 0.0,
        "deep_path_avg_latency_sec": round(float(deep_df["case_latency_sec"].mean()), 3) if len(deep_df) else 0.0,
        "score_shap_only_ablation": {
            "accuracy": round(float(accuracy_score(y_true, shap_preds)), 4),
            "precision": round(float(precision_score(y_true, shap_preds, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, shap_preds, zero_division=0)), 4),
            "f1": round(float(f1_score(y_true, shap_preds, zero_division=0)), 4),
            "avg_latency_seconds": round(shap_only_duration / len(df_eval), 3),
            "provides_evidence_dossier": False,
            "provides_community_subgraph": False,
            "provides_critic_audit": False,
        },
        "avg_latency_seconds": round(eval_duration / len(df_eval), 3),
        "elapsed_seconds": round(eval_duration, 2),
        "gemini_live_enabled": bool(os.getenv("GEMINI_API_KEY")),
    }
    with open("reports/agent_evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    run_blinded_agent_benchmark(num_cases=100)
