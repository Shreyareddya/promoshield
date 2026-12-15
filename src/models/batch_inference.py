"""Phase 16: Scalable Batch Inference on ~2.96M Unlabeled Users.

Streams all unlabeled accounts (label = -1 in node.csv / user_stats.parquet) in bounded
chunks via DuckDB, constructs the leak-free 55-feature vector (behavioral + graph +
strict train-only OOF community fraud prior + GNN embedding slots), and scores every
account using both the Isotonically Calibrated model and the Stacking Ensemble.
"""

import json
import os
import time
from pathlib import Path
from typing import Dict, Any

import duckdb
import joblib
import numpy as np
import pandas as pd

from src.config import settings
from src.features.target_encoding import OutOfFoldCommunityEncoder
from src.models.baselines import load_and_split_data
from src.utils.logger import get_logger
from src.utils.seed import set_seed

logger = get_logger("BatchInference")

UNLABELED_PREDICTIONS_PATH = "data/processed/unlabeled_predictions.parquet"
BATCH_SUMMARY_PATH = "reports/batch_inference_summary.json"


def _assign_risk_tier(prob: float) -> str:
    if prob >= 0.80:
        return "CRITICAL"
    if prob >= 0.50:
        return "HIGH"
    if prob >= 0.25:
        return "MEDIUM"
    return "LOW"


def _assign_action(prob: float, threshold: float) -> str:
    if prob >= 0.50:
        return "RECOMMEND_RESTRICTION"
    if prob >= threshold:
        return "MANUAL_REVIEW"
    return "AUTO_PASS"


def run_batch_inference(
    batch_size: int = 300_000,
    output_path: str = UNLABELED_PREDICTIONS_PATH,
    summary_path: str = BATCH_SUMMARY_PATH,
) -> Dict[str, Any]:
    """Scores all ~2.96M unlabeled users in memory-bounded chunks."""
    set_seed(settings.split.random_state)
    t0 = time.time()
    logger.info("=== PHASE 16: BATCH INFERENCE ON UNLABELED USERS (~2.96M) ===")

    explainer_bundle = joblib.load("data/processed/promoshield_explainer.joblib")
    stacking_bundle = joblib.load("data/processed/promoshield_stacking_ensemble.joblib")

    calibrated_model = explainer_bundle["model"]
    feature_names = explainer_bundle["feature_names"]
    cost_threshold = float(explainer_bundle["calibration"].get("cost_optimal_threshold", 0.0909))

    base_models = stacking_bundle["base_models"]
    meta_learner = stacking_bundle["meta_learner"]
    stacking_features = stacking_bundle["feature_names"]

    # Fit OOF community encoder strictly on the frozen 70% training split (zero leakage)
    train_df, _, _ = load_and_split_data()
    oof_encoder = OutOfFoldCommunityEncoder(
        group_col="community_id",
        target_col="label",
        strategy="k_fold",
        n_splits=settings.leakage.num_folds,
        alpha=settings.leakage.smoothing_prior_alpha,
        random_state=settings.split.random_state,
    )
    oof_encoder.fit_transform_train(train_df)
    comm_rate_map = oof_encoder.train_group_rates_
    global_prior = oof_encoder.global_train_prior_
    logger.info(
        f"Fitted strict train-only OOF community map ({len(comm_rate_map):,} communities, "
        f"global prior={global_prior:.4f})"
    )

    con = duckdb.connect()
    con.execute(f"SET memory_limit='{settings.duckdb_memory_limit}'")

    # Materialize unlabeled user feature join into a temporary DuckDB table for fast chunking
    query = """
    CREATE OR REPLACE TEMP TABLE unlabeled_joined AS
    SELECT
        u.id AS user_id,
        u.group_id AS community_id,
        COALESCE(b.transaction_count, u.activity_count, 0)::DOUBLE AS transaction_count,
        COALESCE(b.unique_skus, 1)::DOUBLE AS unique_skus,
        COALESCE(b.active_days, 1)::DOUBLE AS active_days,
        COALESCE(b.transactions_per_active_day, 1.0)::DOUBLE AS transactions_per_active_day,
        COALESCE(b.r1_transaction_count, 0)::DOUBLE AS r1_transaction_count,
        COALESCE(b.r1_unique_values, 0)::DOUBLE AS r1_unique_values,
        COALESCE(b.r3_transaction_count, 0)::DOUBLE AS r3_transaction_count,
        COALESCE(b.r3_unique_values, 0)::DOUBLE AS r3_unique_values,
        COALESCE(b.r6_transaction_count, 0)::DOUBLE AS r6_transaction_count,
        COALESCE(b.r6_unique_values, 0)::DOUBLE AS r6_unique_values,
        COALESCE(b.r7_transaction_count, 0)::DOUBLE AS r7_transaction_count,
        COALESCE(b.r7_unique_values, 0)::DOUBLE AS r7_unique_values,
        COALESCE(b.r8_transaction_count, 0)::DOUBLE AS r8_transaction_count,
        COALESCE(b.r8_unique_values, 0)::DOUBLE AS r8_unique_values,
        COALESCE(u.degree, 0)::DOUBLE AS degree,
        COALESCE(u.degree, 0)::DOUBLE AS weighted_degree,
        COALESCE(u.r1_deg, 0)::DOUBLE AS r1_degree,
        COALESCE(u.r3_deg, 0)::DOUBLE AS r3_degree,
        COALESCE(u.r6_deg, 0)::DOUBLE AS r6_degree,
        COALESCE(u.r7_deg, 0)::DOUBLE AS r7_degree,
        COALESCE(u.r8_deg, 0)::DOUBLE AS r8_degree,
        COALESCE(u.group_size, 1)::DOUBLE AS community_size
    FROM read_parquet('promo_dashboard/data/user_stats.parquet') u
    LEFT JOIN read_parquet('data/processed/user_behavior_test.parquet') b
        ON u.id = b.user_id
    WHERE u.label = -1
    ORDER BY u.id
    """
    logger.info("Joining unlabeled user graph stats with behavioral features in DuckDB...")
    con.execute(query)
    total_unlabeled = con.execute("SELECT COUNT(*) FROM unlabeled_joined").fetchone()[0]
    logger.info(f"Total unlabeled accounts queued for inference: {total_unlabeled:,}")

    gnn_cols = [c for c in feature_names if c.startswith("gnn_emb_")]
    all_gnn_mmap = None
    all_gnn_path = "data/processed/gnn_embeddings_all_users.npy"
    if os.path.exists(all_gnn_path):
        all_gnn_mmap = np.load(all_gnn_path, mmap_mode="r")
        logger.info(f"Loaded real inductive GraphSAGE embeddings via mmap: {all_gnn_mmap.shape}")
    else:
        logger.warning("Full-graph GNN embeddings not found; falling back to 0.0 padding.")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    tmp_dir = Path("data/processed/batch_chunks")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    chunk_files = []

    offset = 0
    chunk_idx = 0
    tier_counts = {"CRITICAL": 0, "HIGH": 0, "MEDIUM": 0, "LOW": 0}
    action_counts = {"RECOMMEND_RESTRICTION": 0, "MANUAL_REVIEW": 0, "AUTO_PASS": 0}
    score_sum = 0.0
    stacking_sum = 0.0
    flagged_count = 0

    while offset < total_unlabeled:
        chunk_t0 = time.time()
        df_chunk = con.execute(
            f"SELECT * FROM unlabeled_joined LIMIT {batch_size} OFFSET {offset}"
        ).fetchdf()
        if df_chunk.empty:
            break

        # Strict train-only OOF community prior lookup
        df_chunk["community_id_fraud_rate_oof"] = (
            df_chunk["community_id"].map(comm_rate_map).fillna(global_prior).astype(np.float32)
        )

        # Populate inductive GNN embedding slots from full-graph forward pass (zero-pad only if missing)
        if all_gnn_mmap is not None:
            uids = df_chunk["user_id"].values.astype(np.int64)
            valid = (uids >= 0) & (uids < len(all_gnn_mmap))
            emb_chunk = np.zeros((len(df_chunk), len(gnn_cols)), dtype=np.float32)
            if np.any(valid):
                emb_chunk[valid] = all_gnn_mmap[uids[valid], : len(gnn_cols)]
            for j, col in enumerate(gnn_cols):
                df_chunk[col] = emb_chunk[:, j]
        else:
            for col in gnn_cols:
                df_chunk[col] = 0.0

        X_mat = df_chunk[feature_names].fillna(0.0).values.astype(np.float32)
        cal_probs = calibrated_model.predict_proba(X_mat)[:, 1]

        # Stacking ensemble score
        X_stk_df = df_chunk[stacking_features].fillna(0.0)
        base_preds = np.column_stack(
            [m.predict_proba(X_stk_df)[:, 1] for m in base_models.values()]
        )
        stk_probs = meta_learner.predict_proba(base_preds)[:, 1]

        tiers = np.where(
            cal_probs >= 0.80,
            "CRITICAL",
            np.where(cal_probs >= 0.50, "HIGH", np.where(cal_probs >= 0.25, "MEDIUM", "LOW")),
        )
        actions = np.where(
            cal_probs >= 0.50,
            "RECOMMEND_RESTRICTION",
            np.where(cal_probs >= cost_threshold, "MANUAL_REVIEW", "AUTO_PASS"),
        )

        out_df = pd.DataFrame(
            {
                "user_id": df_chunk["user_id"].astype(np.int64),
                "community_id": df_chunk["community_id"].astype(np.int64),
                "degree": df_chunk["degree"].astype(np.int32),
                "transaction_count": df_chunk["transaction_count"].astype(np.int32),
                "community_id_fraud_rate_oof": df_chunk["community_id_fraud_rate_oof"].astype(np.float32),
                "calibrated_risk_score": np.round(cal_probs, 4).astype(np.float32),
                "stacking_risk_score": np.round(stk_probs, 4).astype(np.float32),
                "risk_tier": tiers,
                "recommended_action": actions,
            }
        )

        chunk_file = tmp_dir / f"chunk_{chunk_idx:03d}.parquet"
        out_df.to_parquet(chunk_file, index=False)
        chunk_files.append(chunk_file)

        for k in tier_counts:
            tier_counts[k] += int((tiers == k).sum())
        for k in action_counts:
            action_counts[k] += int((actions == k).sum())

        score_sum += float(cal_probs.sum())
        stacking_sum += float(stk_probs.sum())
        flagged_count += int((cal_probs >= cost_threshold).sum())

        offset += len(df_chunk)
        chunk_idx += 1
        logger.info(
            f"Chunk {chunk_idx:02d}: scored {offset:,}/{total_unlabeled:,} users "
            f"in {time.time() - chunk_t0:.2f}s (mean cal={cal_probs.mean():.4f})"
        )

    # Merge chunk parquets cleanly via DuckDB COPY
    chunk_glob = str(tmp_dir / "chunk_*.parquet").replace("\\", "/")
    con.execute(f"COPY (SELECT * FROM read_parquet('{chunk_glob}')) TO '{output_path}' (FORMAT PARQUET);")

    # Clean up temporary chunk files
    for f in chunk_files:
        if f.exists():
            f.unlink()
    if tmp_dir.exists():
        try:
            tmp_dir.rmdir()
        except OSError:
            pass

    # Compute percentiles & top risky communities from final parquet
    stats_row = con.execute(
        f"""
        SELECT
            COUNT(*) AS total_users,
            AVG(calibrated_risk_score) AS mean_cal_score,
            AVG(stacking_risk_score) AS mean_stk_score,
            QUANTILE_CONT(calibrated_risk_score, 0.50) AS p50_cal_score,
            QUANTILE_CONT(calibrated_risk_score, 0.90) AS p90_cal_score,
            QUANTILE_CONT(calibrated_risk_score, 0.99) AS p99_cal_score
        FROM read_parquet('{output_path}')
        """
    ).fetchone()

    top_users_df = con.execute(
        f"""
        SELECT user_id, community_id, degree, transaction_count, calibrated_risk_score, stacking_risk_score, risk_tier
        FROM read_parquet('{output_path}')
        ORDER BY calibrated_risk_score DESC, stacking_risk_score DESC, degree DESC
        LIMIT 20
        """
    ).fetchdf()

    elapsed = round(time.time() - t0, 2)
    summary = {
        "total_unlabeled_scored": int(stats_row[0]),
        "cost_optimal_threshold": cost_threshold,
        "flagged_above_threshold_count": flagged_count,
        "flagged_above_threshold_pct": round(100.0 * flagged_count / max(1, total_unlabeled), 2),
        "tier_distribution": tier_counts,
        "action_distribution": action_counts,
        "score_summary": {
            "mean_calibrated_score": round(float(stats_row[1]), 4),
            "mean_stacking_score": round(float(stats_row[2]), 4),
            "p50_calibrated_score": round(float(stats_row[3]), 4),
            "p90_calibrated_score": round(float(stats_row[4]), 4),
            "p99_calibrated_score": round(float(stats_row[5]), 4),
        },
        "top_20_unlabeled_users": top_users_df.to_dict(orient="records"),
        "output_parquet": output_path,
        "output_size_mb": round(os.path.getsize(output_path) / (1024 ** 2), 2),
        "elapsed_seconds": elapsed,
    }

    os.makedirs(os.path.dirname(summary_path), exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info("=" * 80)
    logger.info("PHASE 16 BATCH INFERENCE COMPLETED:")
    logger.info(f"  Scored Unlabeled Users: {summary['total_unlabeled_scored']:,}")
    logger.info(f"  Flagged (>= {cost_threshold:.4f}): {flagged_count:,} ({summary['flagged_above_threshold_pct']}%)")
    logger.info(f"  Tier Breakdown:         {tier_counts}")
    logger.info(f"  Action Routing:         {action_counts}")
    logger.info(f"  Elapsed Time:           {elapsed}s | Output: {output_path} ({summary['output_size_mb']} MB)")
    logger.info("=" * 80)

    return summary


if __name__ == "__main__":
    run_batch_inference()
