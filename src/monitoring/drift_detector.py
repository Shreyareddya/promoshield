"""Phase 16: Continuous Concept Drift & Distribution Monitoring (PSI, KS, River ADWIN).

Computes Population Stability Index (PSI), two-sample Kolmogorov-Smirnov (KS) statistics,
and streaming River ADWIN concept drift detection across behavioral, graph, and score
distributions between the training baseline and the ~2.96M unlabeled production batch.
"""

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import duckdb
import joblib
import numpy as np
import pandas as pd
from river.drift import ADWIN
from scipy.stats import ks_2samp

from src.config import settings
from src.features.target_encoding import OutOfFoldCommunityEncoder
from src.models.baselines import load_and_split_data
from src.utils.logger import get_logger
from src.utils.seed import set_seed

logger = get_logger("DriftDetector")

DRIFT_SNAPSHOT_PATH = "reports/drift_monitoring_snapshot.json"
UNLABELED_PREDICTIONS_PATH = "data/processed/unlabeled_predictions.parquet"

MONITORED_FEATURES = [
    "transaction_count",
    "unique_skus",
    "active_days",
    "transactions_per_active_day",
    "r1_transaction_count",
    "r1_unique_values",
    "r3_transaction_count",
    "r3_unique_values",
    "r6_transaction_count",
    "r6_unique_values",
    "r7_transaction_count",
    "r7_unique_values",
    "r8_transaction_count",
    "r8_unique_values",
    "degree",
    "weighted_degree",
    "r1_degree",
    "r3_degree",
    "r6_degree",
    "r7_degree",
    "r8_degree",
    "community_size",
]


def compute_psi(expected: np.ndarray, actual: np.ndarray, buckets: int = 10) -> float:
    """Computes Population Stability Index (PSI) using quantile-based bins on expected."""
    exp = np.asarray(expected, dtype=np.float64)
    act = np.asarray(actual, dtype=np.float64)
    exp = exp[np.isfinite(exp)]
    act = act[np.isfinite(act)]
    if len(exp) == 0 or len(act) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, buckets + 1)
    bin_edges = np.unique(np.quantile(exp, quantiles))
    if len(bin_edges) < 3:
        # Fallback for discrete/constant distributions (e.g. sparse relation degrees)
        min_v = min(exp.min(), act.min())
        max_v = max(exp.max(), act.max())
        if max_v == min_v:
            return 0.0
        bin_edges = np.linspace(min_v, max_v, buckets + 1)

    bin_edges = bin_edges.astype(np.float64)
    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp, bins=bin_edges)
    act_counts, _ = np.histogram(act, bins=bin_edges)

    eps = 1e-6
    exp_pct = np.clip(exp_counts / max(1, len(exp)), eps, None)
    act_pct = np.clip(act_counts / max(1, len(act)), eps, None)

    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return round(max(0.0, psi), 4)


def _classify_drift(psi_score: float, ks_stat: float) -> tuple[bool, str]:
    if psi_score >= 0.25:
        return True, "SEVERE"
    if psi_score >= 0.10 or ks_stat >= 0.15:
        return True, "MODERATE"
    return False, "NONE"


def run_drift_analysis(
    sample_size: int = 50_000,
    snapshot_path: str = DRIFT_SNAPSHOT_PATH,
) -> Dict[str, Any]:
    """Runs PSI, KS, and River ADWIN drift evaluation and saves a snapshot JSON."""
    set_seed(settings.split.random_state)
    t0 = time.time()
    logger.info("=== PHASE 16: RIVER ADWIN & PSI/KS DRIFT ANALYSIS ===")

    con = duckdb.connect()
    con.execute(f"SET memory_limit='{settings.duckdb_memory_limit}'")

    # 1. Reference baseline sample (May 13-20 training behavior + graph stats)
    ref_df = con.execute(
        f"""
        SELECT
            b.user_id,
            b.transaction_count,
            b.unique_skus,
            b.active_days,
            b.transactions_per_active_day,
            b.r1_transaction_count,
            b.r1_unique_values,
            b.r3_transaction_count,
            b.r3_unique_values,
            b.r6_transaction_count,
            b.r6_unique_values,
            b.r7_transaction_count,
            b.r7_unique_values,
            b.r8_transaction_count,
            b.r8_unique_values,
            u.degree,
            u.degree AS weighted_degree,
            u.r1_deg AS r1_degree,
            u.r3_deg AS r3_degree,
            u.r6_deg AS r6_degree,
            u.r7_deg AS r7_degree,
            u.r8_deg AS r8_degree,
            u.group_size AS community_size,
            u.group_id AS community_id
        FROM read_parquet('data/features/promoshield_labeled_features.parquet') lf
        INNER JOIN read_parquet('data/processed/user_behavior_train.parquet') b ON lf.user_id = b.user_id
        INNER JOIN read_parquet('promo_dashboard/data/user_stats.parquet') u ON lf.user_id = u.id
        ORDER BY lf.user_id
        LIMIT {sample_size}
        """
    ).fetchdf()

    # 2. Target/Production unlabeled sample (May 20-28 unlabeled batch)
    cur_df = con.execute(
        f"""
        SELECT
            u.id AS user_id,
            COALESCE(b.transaction_count, u.activity_count, 0) AS transaction_count,
            COALESCE(b.unique_skus, 1) AS unique_skus,
            COALESCE(b.active_days, 1) AS active_days,
            COALESCE(b.transactions_per_active_day, 1.0) AS transactions_per_active_day,
            COALESCE(b.r1_transaction_count, 0) AS r1_transaction_count,
            COALESCE(b.r1_unique_values, 0) AS r1_unique_values,
            COALESCE(b.r3_transaction_count, 0) AS r3_transaction_count,
            COALESCE(b.r3_unique_values, 0) AS r3_unique_values,
            COALESCE(b.r6_transaction_count, 0) AS r6_transaction_count,
            COALESCE(b.r6_unique_values, 0) AS r6_unique_values,
            COALESCE(b.r7_transaction_count, 0) AS r7_transaction_count,
            COALESCE(b.r7_unique_values, 0) AS r7_unique_values,
            COALESCE(b.r8_transaction_count, 0) AS r8_transaction_count,
            COALESCE(b.r8_unique_values, 0) AS r8_unique_values,
            u.degree,
            u.degree AS weighted_degree,
            u.r1_deg AS r1_degree,
            u.r3_deg AS r3_degree,
            u.r6_deg AS r6_degree,
            u.r7_deg AS r7_degree,
            u.r8_deg AS r8_degree,
            u.group_size AS community_size,
            u.group_id AS community_id
        FROM read_parquet('promo_dashboard/data/user_stats.parquet') u
        LEFT JOIN read_parquet('data/processed/user_behavior_test.parquet') b ON u.id = b.user_id
        WHERE u.label = -1
        USING SAMPLE {sample_size} ROWS (RESERVOIR, 42)
        """
    ).fetchdf()

    # 3. Feature-by-feature PSI & KS
    feature_drift: List[Dict[str, Any]] = []
    for feat in MONITORED_FEATURES:
        exp_vals = ref_df[feat].fillna(0).values.astype(np.float64)
        act_vals = cur_df[feat].fillna(0).values.astype(np.float64)
        psi_val = compute_psi(exp_vals, act_vals, buckets=10)
        ks_stat, ks_p = ks_2samp(exp_vals, act_vals)
        ks_stat_r = round(float(ks_stat), 4)
        drift_flag, severity = _classify_drift(psi_val, ks_stat_r)
        feature_drift.append(
            {
                "feature_name": feat,
                "psi_score": psi_val,
                "ks_statistic": ks_stat_r,
                "ks_pvalue": round(float(ks_p), 6),
                "drift_detected": drift_flag,
                "severity": severity,
            }
        )

    # 4. Score PSI (Validation reference vs Unlabeled production batch)
    explainer_bundle = joblib.load("data/processed/promoshield_explainer.joblib")
    model = explainer_bundle["model"]
    feature_names = explainer_bundle["feature_names"]
    gnn_cols = [c for c in feature_names if c.startswith("gnn_emb_")]

    train_df, val_df, _ = load_and_split_data()
    oof_encoder = OutOfFoldCommunityEncoder(
        group_col="community_id",
        target_col="label",
        strategy="k_fold",
        n_splits=settings.leakage.num_folds,
        alpha=settings.leakage.smoothing_prior_alpha,
        random_state=settings.split.random_state,
    )
    oof_encoder.fit_transform_train(train_df)
    val_oof = oof_encoder.transform_eval(val_df)

    val_X = val_df[[c for c in MONITORED_FEATURES]].copy()
    val_X["community_id_fraud_rate_oof"] = val_oof.values
    if os.path.exists("data/processed/gnn_embeddings.parquet"):
        df_gnn = pd.read_parquet("data/processed/gnn_embeddings.parquet")
        m_gnn = val_df[["user_id"]].merge(df_gnn, on="user_id", how="left")
        for c in gnn_cols:
            val_X[c] = m_gnn[c].fillna(0.0).values
    else:
        for c in gnn_cols:
            val_X[c] = 0.0
    ref_scores = model.predict_proba(val_X[feature_names].fillna(0).values)[:, 1]

    if os.path.exists(UNLABELED_PREDICTIONS_PATH):
        act_scores_df = con.execute(
            f"""
            SELECT calibrated_risk_score
            FROM read_parquet('{UNLABELED_PREDICTIONS_PATH}')
            USING SAMPLE {sample_size} ROWS (RESERVOIR, 42)
            """
        ).fetchdf()
        act_scores = act_scores_df["calibrated_risk_score"].values.astype(np.float64)
    else:
        cur_X = cur_df[[c for c in MONITORED_FEATURES]].copy()
        cur_X["community_id_fraud_rate_oof"] = (
            cur_df["community_id"]
            .map(oof_encoder.train_group_rates_)
            .fillna(oof_encoder.global_train_prior_)
        )
        all_gnn_path = "data/processed/gnn_embeddings_all_users.npy"
        if os.path.exists(all_gnn_path):
            all_gnn_mmap = np.load(all_gnn_path, mmap_mode="r")
            uids = cur_df["user_id"].values.astype(np.int64)
            for j, c in enumerate(gnn_cols):
                cur_X[c] = all_gnn_mmap[uids, j]
        else:
            for c in gnn_cols:
                cur_X[c] = 0.0
        act_scores = model.predict_proba(cur_X[feature_names].fillna(0).values)[:, 1]

    score_psi = compute_psi(ref_scores, act_scores, buckets=10)

    # 5. River ADWIN Streaming Concept Drift across Reference -> Production stream
    adwin_alerts: List[Dict[str, Any]] = []
    adwin_streams = {
        "calibrated_risk_score": (ref_scores[:10_000], act_scores[:10_000]),
        "transaction_count": (
            ref_df["transaction_count"].values[:10_000],
            cur_df["transaction_count"].values[:10_000],
        ),
        "transactions_per_active_day": (
            ref_df["transactions_per_active_day"].values[:10_000],
            cur_df["transactions_per_active_day"].values[:10_000],
        ),
        "degree": (ref_df["degree"].values[:10_000], cur_df["degree"].values[:10_000]),
        "r6_degree": (ref_df["r6_degree"].values[:10_000], cur_df["r6_degree"].values[:10_000]),
    }

    for stream_name, (ref_arr, cur_arr) in adwin_streams.items():
        detector = ADWIN(delta=0.002)
        combined = np.concatenate([ref_arr.astype(np.float64), cur_arr.astype(np.float64)])
        pre_mean = float(np.mean(ref_arr))
        post_mean = float(np.mean(cur_arr))
        detections = []
        for idx, val in enumerate(combined):
            detector.update(float(val))
            if detector.drift_detected:
                detections.append(
                    {
                        "stream_index": int(idx),
                        "phase": "production_batch" if idx >= len(ref_arr) else "baseline",
                        "window_estimation": round(float(detector.estimation), 4),
                    }
                )
        if detections:
            # Summarize per-stream alert to avoid flooding the UI
            prod_hits = [d for d in detections if d["phase"] == "production_batch"]
            first_hit = prod_hits[0] if prod_hits else detections[0]
            adwin_alerts.append(
                {
                    "stream": stream_name,
                    "detector": "River ADWIN (delta=0.002)",
                    "alert_count": len(detections),
                    "first_trigger_index": first_hit["stream_index"],
                    "phase": first_hit["phase"],
                    "baseline_mean": round(pre_mean, 4),
                    "current_mean": round(post_mean, 4),
                    "severity": "MODERATE" if abs(post_mean - pre_mean) / (abs(pre_mean) + 1e-6) > 0.15 else "LOW",
                }
            )

    snapshot = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "score_psi": score_psi,
        "reference_sample_size": int(len(ref_df)),
        "production_sample_size": int(len(cur_df)),
        "feature_drift": feature_drift,
        "adwin_alerts": adwin_alerts,
        "elapsed_seconds": round(time.time() - t0, 2),
    }

    os.makedirs(os.path.dirname(snapshot_path), exist_ok=True)
    with open(snapshot_path, "w", encoding="utf-8") as f:
        json.dump(snapshot, f, indent=2)

    drifted_count = sum(1 for item in feature_drift if item["drift_detected"])
    logger.info(
        f"Drift analysis complete in {snapshot['elapsed_seconds']}s | "
        f"Score PSI={score_psi:.4f} | Drifted features={drifted_count}/{len(feature_drift)} | "
        f"ADWIN alerts={len(adwin_alerts)}"
    )
    return snapshot


def get_drift_snapshot(force_refresh: bool = False) -> Dict[str, Any]:
    """Returns cached drift snapshot or computes a fresh one."""
    if not force_refresh and os.path.exists(DRIFT_SNAPSHOT_PATH):
        with open(DRIFT_SNAPSHOT_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return run_drift_analysis()


if __name__ == "__main__":
    run_drift_analysis()
