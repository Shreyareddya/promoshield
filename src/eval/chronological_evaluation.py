"""Step 6: Chronological Out-of-Time Evaluation.

Trains models strictly on the historical training period (order_train.csv: May 13 - May 20)
and evaluates them on the forward testing period (order_test.csv: May 20 - May 28).
Quantifies the temporal generalization gap compared to the random stratified cross-validation split.
"""

import os
import time
import duckdb
import numpy as np
import pandas as pd
from typing import Dict, Tuple

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score,
    average_precision_score, accuracy_score
)
from xgboost import XGBClassifier

from src.config import settings
from src.utils.logger import get_logger
from src.utils.seed import set_seed
from src.features.target_encoding import OutOfFoldCommunityEncoder
from src.models.baselines import load_and_split_data
from src.eval.run_graph_baselines_comparison import compute_precision_at_k

logger = get_logger("ChronologicalEvaluation")

def generate_test_behavioral_features(
    order_test_path: str = "data/raw/order_test.csv",
    output_path: str = "data/processed/user_behavior_test.parquet"
) -> str:
    """Extracts user behavioral features from order_test.csv (May 20 - May 28) using DuckDB."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    if os.path.exists(output_path):
        logger.info(f"Test behavioral features already exist at: {output_path}")
        return output_path

    logger.info(f"Extracting user behavioral features from {order_test_path}...")
    t0 = time.time()
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{settings.duckdb_memory_limit}'")

    query = f"""
    COPY (
        SELECT
            id AS user_id,
            COUNT(*) AS transaction_count,
            COUNT(DISTINCT sku_id) AS unique_skus,
            COUNT(DISTINCT order_time) AS active_days,
            ROUND(COUNT(*)::DOUBLE / NULLIF(COUNT(DISTINCT order_time), 0), 4) AS transactions_per_active_day,

            COUNT(r1) AS r1_transaction_count,
            COUNT(DISTINCT r1) AS r1_unique_values,

            COUNT(r3) AS r3_transaction_count,
            COUNT(DISTINCT r3) AS r3_unique_values,

            COUNT(r6) AS r6_transaction_count,
            COUNT(DISTINCT r6) AS r6_unique_values,

            COUNT(r7) AS r7_transaction_count,
            COUNT(DISTINCT r7) AS r7_unique_values,

            COUNT(r8) AS r8_transaction_count,
            COUNT(DISTINCT r8) AS r8_unique_values

        FROM read_csv_auto('{order_test_path}', header=true)
        GROUP BY id
    ) TO '{output_path}'
    (FORMAT PARQUET);
    """
    con.execute(query)
    logger.info(f"Generated user_behavior_test.parquet in {time.time()-t0:.1f}s ({os.path.getsize(output_path)/1024**2:.1f} MB)")
    return output_path

def run_chronological_evaluation():
    set_seed(settings.split.random_state)
    logger.info("=== STEP 6: CHRONOLOGICAL OUT-OF-TIME EVALUATION ===")

    # 1. Ensure test behavioral features exist
    generate_test_behavioral_features()

    # 2. Load frozen split data (which contains train, val, test user splits and labels)
    train_df, val_df, test_df = load_and_split_data()
    y_train = train_df["label"].astype(int).values
    y_val = val_df["label"].astype(int).values
    y_test = test_df["label"].astype(int).values

    # 3. Load test behavior features
    logger.info("Loading test behavior features (May 20 - May 28)...")
    con = duckdb.connect()
    df_test_beh = con.execute("SELECT * FROM read_parquet('data/processed/user_behavior_test.parquet')").df()

    behavior_cols = [
        "transaction_count", "unique_skus", "active_days", "transactions_per_active_day",
        "r1_transaction_count", "r1_unique_values", "r3_transaction_count", "r3_unique_values",
        "r6_transaction_count", "r6_unique_values", "r7_transaction_count", "r7_unique_values",
        "r8_transaction_count", "r8_unique_values"
    ]
    graph_cols = ["degree", "weighted_degree", "r1_degree", "r3_degree", "r6_degree", "r7_degree", "r8_degree"]
    community_cols = ["community_size"]

    # Merge forward test behavioral features for validation and test splits
    def attach_forward_behavior(split_df: pd.DataFrame) -> pd.DataFrame:
        merged = split_df[["user_id"]].merge(df_test_beh, on="user_id", how="left")
        for col in behavior_cols:
            merged[col] = merged[col].fillna(0)
        return merged[behavior_cols]

    Xb_test_forward_val = attach_forward_behavior(val_df)
    Xb_test_forward_test = attach_forward_behavior(test_df)

    # Historical behavioral features for training
    Xb_train_hist = train_df[behavior_cols].copy()

    # Graph features & OOF target encoding
    oof_encoder = OutOfFoldCommunityEncoder(
        group_col="community_id",
        target_col="label",
        strategy="k_fold",
        n_splits=settings.leakage.num_folds,
        alpha=settings.leakage.smoothing_prior_alpha,
        random_state=settings.split.random_state
    )
    edge_oof_tr = oof_encoder.fit_transform_train(train_df)
    edge_oof_va = oof_encoder.transform_eval(val_df)
    edge_oof_te = oof_encoder.transform_eval(test_df)

    Xg_train = pd.concat([train_df[graph_cols + community_cols], edge_oof_tr], axis=1)
    Xg_val = pd.concat([val_df[graph_cols + community_cols], edge_oof_va], axis=1)
    Xg_test = pd.concat([test_df[graph_cols + community_cols], edge_oof_te], axis=1)

    # 4. Construct Feature Sets for Chronological Comparison:
    # Setup A: Behavioral (Trained on Train Week May 13-20 -> Evaluated on Test Week May 20-28)
    # Setup B: Graph Structural (Evaluated with graph state)
    # Setup C: Full Combined PromoShield (Historical Behavioral + Graph -> Forward Behavioral + Graph)
    eval_setups = {
        "Behavioral (Out-of-Time Forward)": {
            "train": Xb_train_hist,
            "val": Xb_test_forward_val,
            "test": Xb_test_forward_test
        },
        "Graph Structural (Out-of-Time Forward)": {
            "train": Xg_train,
            "val": Xg_val,
            "test": Xg_test
        },
        "Combined PromoShield (Chronological OOT)": {
            "train": pd.concat([Xb_train_hist, Xg_train], axis=1),
            "val": pd.concat([Xb_test_forward_val, Xg_val], axis=1),
            "test": pd.concat([Xb_test_forward_test, Xg_test], axis=1)
        }
    }

    class_ratio = float((y_train == 0).sum() / (y_train == 1).sum())
    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(class_weight="balanced", max_iter=2000, random_state=settings.split.random_state))
        ]),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=15, min_samples_split=5, min_samples_leaf=2,
            class_weight="balanced_subsample", n_jobs=-1, random_state=settings.split.random_state
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=class_ratio, eval_metric="logloss", n_jobs=-1, random_state=settings.split.random_state
        )
    }

    records = []
    for setup_name, data in eval_setups.items():
        logger.info(f"\nEvaluating Setup: {setup_name}")
        X_tr = data["train"].fillna(0).values
        X_va = data["val"].fillna(0).values
        X_te = data["test"].fillna(0).values

        for m_name, model in models.items():
            t0 = time.time()
            model.fit(X_tr, y_train)
            fit_time = time.time() - t0

            val_prob = model.predict_proba(X_va)[:, 1]
            test_prob = model.predict_proba(X_te)[:, 1]

            val_pred = (val_prob >= 0.5).astype(int)
            test_pred = (test_prob >= 0.5).astype(int)

            val_pr_auc = average_precision_score(y_val, val_prob)
            test_pr_auc = average_precision_score(y_test, test_prob)
            val_roc_auc = roc_auc_score(y_val, val_prob)
            test_roc_auc = roc_auc_score(y_test, test_prob)

            test_acc = accuracy_score(y_test, test_pred)
            test_f1 = f1_score(y_test, test_pred, zero_division=0)
            test_p100 = compute_precision_at_k(y_test, test_prob, 100)
            test_p500 = compute_precision_at_k(y_test, test_prob, 500)

            logger.info(
                f"[{setup_name}] {m_name:20s} | "
                f"Val PR-AUC={val_pr_auc:.4f} | Test PR-AUC={test_pr_auc:.4f} | "
                f"Test ROC={test_roc_auc:.4f} | F1={test_f1:.4f} | P@100={test_p100:.2%} | P@500={test_p500:.2%}"
            )

            records.append({
                "Evaluation_Type": "Chronological (May 13-20 Train -> May 20-28 Test)",
                "Feature_Setup": setup_name,
                "Model": m_name,
                "Val_PR_AUC": round(val_pr_auc, 4),
                "Test_PR_AUC": round(test_pr_auc, 4),
                "Val_ROC_AUC": round(val_roc_auc, 4),
                "Test_ROC_AUC": round(test_roc_auc, 4),
                "Test_Accuracy": round(test_acc, 4),
                "Test_F1": round(test_f1, 4),
                "Precision@100": round(test_p100, 4),
                "Precision@500": round(test_p500, 4),
                "Train_Time_Sec": round(fit_time, 2)
            })

    df_oot = pd.DataFrame(records)
    out_csv = "reports/chronological_evaluation_results.csv"
    df_oot.to_csv(out_csv, index=False)
    logger.info(f"Saved chronological evaluation results to {out_csv}")

    print("\n" + "="*90)
    print("CHRONOLOGICAL EVALUATION SUMMARY")
    print("="*90)
    print(df_oot.to_string(index=False))

    return df_oot

if __name__ == "__main__":
    run_chronological_evaluation()
