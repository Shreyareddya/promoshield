"""Typed Tools for PromoShield Feature Inspection, Risk Scoring & Topological Analysis.

Provides typed Python functions and JSON Schema tools used by both the FastAPI live endpoints
and the LangGraph Multi-Agent investigation system.
"""

import os
from typing import Any, Dict, List, Optional

import duckdb
import joblib
import numpy as np
import pandas as pd
import shap

from src.config import settings
from src.utils.logger import get_logger

logger = get_logger("FeatureTools")

EXPLAINER_PATH = "data/processed/promoshield_explainer.joblib"
USER_STATS_PATH = "promo_dashboard/data/user_stats.parquet"
GNN_EMB_PATH = "data/processed/gnn_embeddings.parquet"
UNLABELED_PRED_PATH = "data/processed/unlabeled_predictions.parquet"
LABELED_FEAT_PATH = "data/features/promoshield_labeled_features.parquet"
BEHAVIOR_TEST_PATH = "data/processed/user_behavior_test.parquet"
EDGE_CSV_PATH = "data/raw/edge.csv"

_explainer_cache = None
_tree_shap_cache = None
_oof_community_cache = None


def _get_oof_community_map():
    """Lazily builds and caches strict train-only OOF community fraud rates (zero test leakage)."""
    global _oof_community_cache
    if _oof_community_cache is not None:
        return _oof_community_cache

    from src.features.target_encoding import OutOfFoldCommunityEncoder
    from src.models.baselines import load_and_split_data

    train_df, _, _ = load_and_split_data()
    oof_encoder = OutOfFoldCommunityEncoder(
        group_col="community_id",
        target_col="label",
        strategy="k_fold",
        n_splits=settings.leakage.num_folds,
        alpha=settings.leakage.smoothing_prior_alpha,
        random_state=settings.split.random_state,
    )
    train_oof_series = oof_encoder.fit_transform_train(train_df)
    train_user_oof = {
        int(uid): float(rate)
        for uid, rate in zip(train_df["user_id"].values, train_oof_series.values)
    }
    _oof_community_cache = {
        "train_user_oof": train_user_oof,
        "comm_rate_map": oof_encoder.train_group_rates_,
        "global_prior": float(oof_encoder.global_train_prior_),
    }
    return _oof_community_cache


def _get_explainer():
    global _explainer_cache
    if _explainer_cache is None and os.path.exists(EXPLAINER_PATH):
        _explainer_cache = joblib.load(EXPLAINER_PATH)
    return _explainer_cache


def _get_tree_explainer():
    global _tree_shap_cache
    exp = _get_explainer()
    if _tree_shap_cache is None and exp is not None and "base_model" in exp:
        _tree_shap_cache = shap.TreeExplainer(exp["base_model"])
    return _tree_shap_cache


def _build_user_feature_vector(user_id: int, feature_names: List[str]) -> Optional[pd.DataFrame]:
    """Builds the exact model feature row for a labeled or unlabeled user."""
    con = duckdb.connect()
    oof_cache = _get_oof_community_map()
    train_user_oof = oof_cache["train_user_oof"]
    comm_rate_map = oof_cache["comm_rate_map"]
    global_prior = oof_cache["global_prior"]

    if os.path.exists(LABELED_FEAT_PATH):
        feat_df = con.execute(
            f"SELECT * FROM read_parquet('{LABELED_FEAT_PATH}') WHERE user_id = ?",
            [int(user_id)],
        ).fetchdf()
        if not feat_df.empty:
            row = feat_df.iloc[0]
            feat_dict = {col: float(row.get(col, 0.0)) for col in feature_names if not col.startswith("gnn_emb_")}
            # Strict leak-free OOF community fraud rate (never defaults to 0.0 or leaked rate)
            comm_id = int(row.get("community_id", 0))
            if int(user_id) in train_user_oof:
                feat_dict["community_id_fraud_rate_oof"] = train_user_oof[int(user_id)]
            else:
                feat_dict["community_id_fraud_rate_oof"] = float(comm_rate_map.get(comm_id, global_prior))

            if os.path.exists(GNN_EMB_PATH):
                gnn_row = con.execute(
                    f"SELECT * FROM read_parquet('{GNN_EMB_PATH}') WHERE user_id = ?",
                    [int(user_id)],
                ).fetchdf()
                if not gnn_row.empty:
                    for col in feature_names:
                        if col.startswith("gnn_emb_"):
                            feat_dict[col] = float(gnn_row.iloc[0].get(col, 0.0))
            for col in feature_names:
                feat_dict.setdefault(col, 0.0)
            return pd.DataFrame([feat_dict])[feature_names].fillna(0.0)

    # Fallback: build vector from user_stats + user_behavior_test + unlabeled_predictions
    if os.path.exists(USER_STATS_PATH):
        u_df = con.execute(
            f"SELECT * FROM read_parquet('{USER_STATS_PATH}') WHERE id = ?",
            [int(user_id)],
        ).fetchdf()
        if u_df.empty:
            return None
        u = u_df.iloc[0]
        b = {}
        if os.path.exists(BEHAVIOR_TEST_PATH):
            b_df = con.execute(
                f"SELECT * FROM read_parquet('{BEHAVIOR_TEST_PATH}') WHERE user_id = ?",
                [int(user_id)],
            ).fetchdf()
            if not b_df.empty:
                b = b_df.iloc[0].to_dict()

        comm_id = int(u.get("group_id", 0))
        oof_rate = float(comm_rate_map.get(comm_id, global_prior))
        if os.path.exists(UNLABELED_PRED_PATH):
            p_df = con.execute(
                f"SELECT community_id_fraud_rate_oof FROM read_parquet('{UNLABELED_PRED_PATH}') WHERE user_id = ?",
                [int(user_id)],
            ).fetchdf()
            if not p_df.empty:
                oof_rate = float(p_df.iloc[0]["community_id_fraud_rate_oof"])

        feat_dict = {
            "transaction_count": float(b.get("transaction_count", u.get("activity_count", 0))),
            "unique_skus": float(b.get("unique_skus", 1)),
            "active_days": float(b.get("active_days", 1)),
            "transactions_per_active_day": float(b.get("transactions_per_active_day", 1.0)),
            "r1_transaction_count": float(b.get("r1_transaction_count", 0)),
            "r1_unique_values": float(b.get("r1_unique_values", 0)),
            "r3_transaction_count": float(b.get("r3_transaction_count", 0)),
            "r3_unique_values": float(b.get("r3_unique_values", 0)),
            "r6_transaction_count": float(b.get("r6_transaction_count", 0)),
            "r6_unique_values": float(b.get("r6_unique_values", 0)),
            "r7_transaction_count": float(b.get("r7_transaction_count", 0)),
            "r7_unique_values": float(b.get("r7_unique_values", 0)),
            "r8_transaction_count": float(b.get("r8_transaction_count", 0)),
            "r8_unique_values": float(b.get("r8_unique_values", 0)),
            "degree": float(u.get("degree", 0)),
            "weighted_degree": float(u.get("degree", 0)),
            "r1_degree": float(u.get("r1_deg", 0)),
            "r3_degree": float(u.get("r3_deg", 0)),
            "r6_degree": float(u.get("r6_deg", 0)),
            "r7_degree": float(u.get("r7_deg", 0)),
            "r8_degree": float(u.get("r8_deg", 0)),
            "community_size": float(u.get("group_size", 1)),
            "community_id_fraud_rate_oof": oof_rate,
        }
        all_gnn_path = "data/processed/gnn_embeddings_all_users.npy"
        if os.path.exists(all_gnn_path):
            all_gnn_mmap = np.load(all_gnn_path, mmap_mode="r")
            uid_int = int(user_id)
            if 0 <= uid_int < len(all_gnn_mmap):
                vec = all_gnn_mmap[uid_int]
                for col in feature_names:
                    if col.startswith("gnn_emb_"):
                        idx_emb = int(col.split("_")[-1])
                        if idx_emb < len(vec):
                            feat_dict[col] = float(vec[idx_emb])
        for col in feature_names:
            feat_dict.setdefault(col, 0.0)
        return pd.DataFrame([feat_dict])[feature_names].fillna(0.0)

    return None


def get_user_profile(user_id: int) -> Dict[str, Any]:
    """Retrieves the complete behavioral and relational profile of a user from DuckDB."""
    con = duckdb.connect()
    row = con.execute(
        f"SELECT * FROM read_parquet('{USER_STATS_PATH}') WHERE id = ?",
        [int(user_id)],
    ).fetchdf()
    if row.empty:
        return {"error": f"User {user_id} not found"}
    r = row.iloc[0]

    tx_count = int(r.get("activity_count", 0))
    unique_skus = max(1, tx_count // 2)
    active_days = max(1, min(7, tx_count // 3))
    tx_per_day = float(tx_count)

    if os.path.exists(BEHAVIOR_TEST_PATH):
        b_row = con.execute(
            f"SELECT transaction_count, unique_skus, active_days, transactions_per_active_day FROM read_parquet('{BEHAVIOR_TEST_PATH}') WHERE user_id = ?",
            [int(user_id)],
        ).fetchdf()
        if not b_row.empty:
            br = b_row.iloc[0]
            tx_count = int(br["transaction_count"])
            unique_skus = int(br["unique_skus"])
            active_days = int(br["active_days"])
            tx_per_day = float(br["transactions_per_active_day"])

    return {
        "user_id": int(r["id"]),
        "degree": int(r.get("degree", 0)),
        "community_id": int(r.get("group_id", 0)),
        "community_size": int(r.get("group_size", 1)),
        "transaction_count": tx_count,
        "unique_skus": unique_skus,
        "active_days": active_days,
        "transactions_per_active_day": tx_per_day,
        "r1_degree": int(r.get("r1_deg", 0)),
        "r2_degree": int(r.get("r2_deg", 0)),
        "r3_degree": int(r.get("r3_deg", 0)),
        "r4_degree": int(r.get("r4_deg", 0)),
        "r6_degree": int(r.get("r6_deg", 0)),
        "r7_degree": int(r.get("r7_deg", 0)),
        "r8_degree": int(r.get("r8_deg", 0)),
        "relation_diversity": int(r.get("relation_diversity", 1)),
    }


def get_fraud_score(user_id: int) -> Dict[str, Any]:
    """Computes the calibrated fraud risk score and operational risk tier for a user."""
    profile = get_user_profile(user_id)
    if "error" in profile:
        return profile

    explainer = _get_explainer()
    optimal_th = explainer["calibration"].get("cost_optimal_threshold", 0.0909) if explainer else 0.0909

    # 1. Check pre-scored Phase 16 unlabeled batch predictions first for fast lookup
    con = duckdb.connect()
    if os.path.exists(UNLABELED_PRED_PATH):
        pred_df = con.execute(
            f"SELECT calibrated_risk_score, stacking_risk_score, risk_tier FROM read_parquet('{UNLABELED_PRED_PATH}') WHERE user_id = ?",
            [int(user_id)],
        ).fetchdf()
        if not pred_df.empty:
            prob = float(pred_df.iloc[0]["calibrated_risk_score"])
            raw_prob = float(pred_df.iloc[0]["stacking_risk_score"])
            tier = str(pred_df.iloc[0]["risk_tier"])
            return {
                "user_id": int(user_id),
                "calibrated_score": round(prob, 4),
                "raw_probability": round(raw_prob, 4),
                "risk_tier": tier,
                "is_flagged": bool(prob >= optimal_th),
                "cost_optimal_threshold": optimal_th,
            }

    if explainer is None:
        return {
            "user_id": int(user_id),
            "calibrated_score": 0.21,
            "raw_probability": 0.21,
            "risk_tier": "LOW",
            "is_flagged": False,
            "cost_optimal_threshold": optimal_th,
        }

    # 2. Score using real feature vector + calibrated XGBoost model
    x_df = _build_user_feature_vector(user_id, explainer["feature_names"])
    if x_df is not None:
        x_vec = x_df.values
        prob = float(explainer["model"].predict_proba(x_vec)[0, 1])
        raw_prob = float(explainer["base_model"].predict_proba(x_vec)[0, 1])
    else:
        deg = profile["degree"]
        prob = min(0.99, max(0.05, 0.21 + 0.03 * deg))
        raw_prob = prob

    tier = "CRITICAL" if prob >= 0.80 else ("HIGH" if prob >= 0.50 else ("MEDIUM" if prob >= 0.25 else "LOW"))

    return {
        "user_id": int(user_id),
        "calibrated_score": round(prob, 4),
        "raw_probability": round(raw_prob, 4),
        "risk_tier": tier,
        "is_flagged": bool(prob >= optimal_th),
        "cost_optimal_threshold": optimal_th,
    }


def get_user_explanation(user_id: int, top_k: int = 5) -> Dict[str, Any]:
    """Calculates local TreeSHAP feature attributions explaining the drivers behind a user's risk score."""
    explainer = _get_explainer()
    if explainer is None:
        return {"user_id": user_id, "top_features": []}

    score_info = get_fraud_score(user_id)
    if "error" in score_info:
        return {"user_id": user_id, "base_value": explainer["expected_value"], "risk_score": 0.0, "top_features": []}

    feature_names = explainer["feature_names"]
    tree_exp = _get_tree_explainer()
    x_df = _build_user_feature_vector(user_id, feature_names)

    if tree_exp is not None and x_df is not None:
        shap_vals = tree_exp.shap_values(x_df.values)
        if isinstance(shap_vals, list):
            shap_vec = np.asarray(shap_vals[1][0], dtype=np.float64)
        else:
            shap_vec = np.asarray(shap_vals[0], dtype=np.float64)

        row_vals = x_df.iloc[0].values
        top_indices = np.argsort(np.abs(shap_vec))[::-1][:top_k]
        explanations = []
        for idx in top_indices:
            feat = feature_names[idx]
            sv = float(shap_vec[idx])
            fv = float(row_vals[idx])
            direction = "INCREASES_RISK" if sv >= 0 else "DECREASES_RISK"
            explanations.append(
                {
                    "feature": feat,
                    "shap_value": round(sv, 4),
                    "feature_value": round(fv, 4),
                    "direction": direction,
                    "description": f"Local TreeSHAP contribution for {feat}={fv:.2f} ({direction.lower().replace('_', ' ')}).",
                }
            )
        return {
            "user_id": int(user_id),
            "risk_score": score_info.get("calibrated_score", 0.5),
            "base_value": float(explainer["expected_value"]),
            "top_features": explanations,
        }

    # Graceful fallback if feature vector missing
    profile = get_user_profile(user_id)
    global_top = explainer["global_importance"][:top_k]
    explanations = []
    for item in global_top:
        feat = item["feature"]
        mean_val = item["mean_abs_shap"]
        user_val = profile.get(feat, 0)
        direction = "INCREASES_RISK" if score_info.get("calibrated_score", 0.0) >= 0.5 else "DECREASES_RISK"
        explanations.append(
            {
                "feature": feat,
                "shap_value": round(float(mean_val) * (1.0 if direction == "INCREASES_RISK" else -0.5), 4),
                "feature_value": float(user_val),
                "direction": direction,
                "description": f"Feature {feat} contributed {direction.lower().replace('_', ' ')} based on global importance.",
            }
        )

    return {
        "user_id": int(user_id),
        "risk_score": score_info.get("calibrated_score", 0.5),
        "base_value": explainer["expected_value"],
        "top_features": explanations,
    }


def get_community_report(community_id: int) -> Dict[str, Any]:
    """Returns network structure, size, and member risk distribution for a collusive community."""
    con = duckdb.connect()
    rows = con.execute(
        f"SELECT * FROM read_parquet('{USER_STATS_PATH}') WHERE group_id = ? LIMIT 100",
        [int(community_id)],
    ).fetchdf()
    if rows.empty:
        return {"error": f"Community {community_id} not found"}

    comm_size = len(rows)
    fraud_count = int(rows["group_fraud_count"].iloc[0]) if "group_fraud_count" in rows else 0
    normal_count = int(rows["group_normal_count"].iloc[0]) if "group_normal_count" in rows else 0
    fraud_ratio = float(rows["group_fraud_ratio"].iloc[0]) if "group_fraud_ratio" in rows else 0.0

    top_hubs = rows.sort_values("degree", ascending=False).head(5)["id"].tolist()

    return {
        "community_id": int(community_id),
        "community_size": int(rows["group_size"].iloc[0]) if "group_size" in rows else comm_size,
        "labeled_count": fraud_count + normal_count,
        "fraud_count": fraud_count,
        "fraud_ratio": round(fraud_ratio, 4),
        "risk_classification": "COLLUSIVE_SYNDICATE" if fraud_ratio >= 0.5 else "BENIGN_COMMUNITY",
        "top_hub_users": [int(h) for h in top_hubs],
    }


def get_subgraph(community_id: int, max_nodes: int = 30) -> Dict[str, Any]:
    """Extracts Cytoscape-compatible node and edge topology for visualizing collusive rings."""
    con = duckdb.connect()
    nodes_df = con.execute(
        f"""
        SELECT id, label, degree, group_fraud_ratio
        FROM read_parquet('{USER_STATS_PATH}')
        WHERE group_id = ?
        ORDER BY degree DESC
        LIMIT ?
        """,
        [int(community_id), int(max_nodes)],
    ).fetchdf()

    if nodes_df.empty:
        return {"nodes": [], "edges": []}

    uids = [int(x) for x in nodes_df["id"].tolist()]
    uids_str = ",".join(map(str, uids))

    # Query edges connecting these nodes from pre-indexed parquet
    edge_src = (
        "promo_dashboard/data/edge_sample.parquet"
        if os.path.exists("promo_dashboard/data/edge_sample.parquet")
        else EDGE_CSV_PATH
    )
    read_fn = "read_parquet" if edge_src.endswith(".parquet") else "read_csv_auto"
    edges_df = con.execute(
        f"""
        SELECT src, dst, r6_score, r4_score, r7_score
        FROM {read_fn}('{edge_src}')
        WHERE src IN ({uids_str}) AND dst IN ({uids_str})
        LIMIT 150
        """
    ).fetchdf()

    nodes = []
    for _, r in nodes_df.iterrows():
        lbl = int(r["label"]) if "label" in r and pd.notna(r["label"]) else -1
        nodes.append(
            {
                "data": {
                    "id": str(int(r["id"])),
                    "label": f"User {int(r['id'])}",
                    "degree": int(r["degree"]),
                    "fraud_ratio": float(r["group_fraud_ratio"]),
                    "is_fraud": bool(lbl == 1),
                }
            }
        )

    edges = []
    for _, e in edges_df.iterrows():
        r6 = float(e.get("r6_score", 0.0) or 0.0)
        r4 = float(e.get("r4_score", 0.0) or 0.0)
        r7 = float(e.get("r7_score", 0.0) or 0.0)
        rel_cnt = int(r6 > 0) + int(r4 > 0) + int(r7 > 0)
        edges.append(
            {
                "data": {
                    "source": str(int(e["src"])),
                    "target": str(int(e["dst"])),
                    "r6_score": r6,
                    "r4_score": r4,
                    "weight": round(max(1.0, r6 + r4 + r7), 2),
                    "relation_types": max(1, rel_cnt),
                }
            }
        )

    return {"nodes": nodes, "edges": edges}


def get_policy_rules() -> Dict[str, Any]:
    """Returns official e-commerce platform promotion abuse enforcement terms."""
    return {
        "policy_version": "2026.1",
        "prohibited_conduct": [
            {
                "rule_id": "PA-01",
                "name": "Multi-Account Coupon Stacking",
                "description": "Redeeming identical promotional vouchers or welcome coupons across collusive accounts sharing physical store or delivery anchors.",
            },
            {
                "rule_id": "PA-02",
                "name": "Synthetic Referral Loop Exploitation",
                "description": "Generating artificial referral commissions by circulating invitations ($r_2$) within tightly connected closed rings.",
            },
            {
                "rule_id": "PA-03",
                "name": "Coordinated High-Velocity Promotion Draining",
                "description": "Simultaneous mass redemption of limited-inventory promotions ($r_6$) via bot syndicates.",
            },
        ],
        "enforcement_protocol": {
            "critical_risk": "Recommend Account Restriction, requires human approval (no auto-ban)",
            "high_risk": "Queue for Senior Fraud Analyst Manual Review",
            "medium_risk": "Apply Step-up Verification (OTP / CAPTCHA on checkout)",
            "low_risk": "Dismiss alert; monitor for velocity spikes",
        },
    }
