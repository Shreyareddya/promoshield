"""Phase 9: Baseline Model Reproduction & Leakage Audit Engine.

Executes the 3x3 baseline matrix on frozen 70/15/15 stratified partitions
and performs comparative leakage auditing against naive global target encoding.
"""

import json
import os
import time
from pathlib import Path
from typing import Dict, List, Any, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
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

logger = get_logger("Baselines")

def load_and_split_data(data_path: str = "data/features/promoshield_labeled_features.parquet") -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Loads labeled dataset and partitions into frozen 70/15/15 stratified train/val/test splits."""
    df = pd.read_parquet(data_path)
    y = df["label"].astype(int)

    indices = np.arange(len(df))
    train_idx, temp_idx = train_test_split(
        indices,
        test_size=(settings.split.val_ratio + settings.split.test_ratio),
        random_state=settings.split.random_state,
        stratify=y
    )

    test_prop = settings.split.test_ratio / (settings.split.val_ratio + settings.split.test_ratio)
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=test_prop,
        random_state=settings.split.random_state,
        stratify=y.iloc[temp_idx]
    )

    train_df = df.iloc[train_idx].copy().reset_index(drop=True)
    val_df = df.iloc[val_idx].copy().reset_index(drop=True)
    test_df = df.iloc[test_idx].copy().reset_index(drop=True)

    logger.info(f"Split completed: Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")
    return train_df, val_df, test_df

def prepare_feature_configurations(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame) -> Dict[str, Dict[str, pd.DataFrame]]:
    """Generates feature matrices across all analytical configurations."""
    behavior_cols = [
        "transaction_count", "unique_skus", "active_days", "transactions_per_active_day",
        "r1_transaction_count", "r1_unique_values", "r3_transaction_count", "r3_unique_values",
        "r6_transaction_count", "r6_unique_values", "r7_transaction_count", "r7_unique_values",
        "r8_transaction_count", "r8_unique_values"
    ]

    graph_cols = [
        "degree", "weighted_degree", "r1_degree", "r3_degree", "r6_degree", "r7_degree", "r8_degree"
    ]

    community_cols = ["community_size"]

    # 1. Behavioral Only
    Xb_train = train_df[behavior_cols].copy()
    Xb_val = val_df[behavior_cols].copy()
    Xb_test = test_df[behavior_cols].copy()

    # 2. Graph Structural Only
    Xg_train = train_df[graph_cols].copy()
    Xg_val = val_df[graph_cols].copy()
    Xg_test = test_df[graph_cols].copy()

    # 3. Combined PromoShield (Strict Out-of-Fold Leak-Free Encoding)
    logger.info("Computing K-Fold Out-of-Fold community target encodings for training set...")
    oof_encoder = OutOfFoldCommunityEncoder(
        group_col="community_id",
        target_col="label",
        strategy="k_fold",
        n_splits=settings.leakage.num_folds,
        alpha=settings.leakage.smoothing_prior_alpha,
        random_state=settings.split.random_state
    )

    train_oof_rate = oof_encoder.fit_transform_train(train_df)
    val_oof_rate = oof_encoder.transform_eval(val_df)
    test_oof_rate = oof_encoder.transform_eval(test_df)

    Xc_train = pd.concat([train_df[behavior_cols + graph_cols + community_cols], train_oof_rate], axis=1)
    Xc_val = pd.concat([val_df[behavior_cols + graph_cols + community_cols], val_oof_rate], axis=1)
    Xc_test = pd.concat([test_df[behavior_cols + graph_cols + community_cols], test_oof_rate], axis=1)

    # 4. Leakage Comparison Configuration (Naive Leaked Global Rate)
    X_leak_train = train_df[behavior_cols + graph_cols + community_cols + ["naive_leaked_community_fraud_rate"]].copy()
    X_leak_val = val_df[behavior_cols + graph_cols + community_cols + ["naive_leaked_community_fraud_rate"]].copy()
    X_leak_test = test_df[behavior_cols + graph_cols + community_cols + ["naive_leaked_community_fraud_rate"]].copy()

    return {
        "Behavioral Only": {"train": Xb_train, "val": Xb_val, "test": Xb_test},
        "Graph Structural Only": {"train": Xg_train, "val": Xg_val, "test": Xg_test},
        "Combined PromoShield (OOF Leak-Free)": {"train": Xc_train, "val": Xc_val, "test": Xc_test},
        "Combined PromoShield (Naive Leaked)": {"train": X_leak_train, "val": X_leak_val, "test": X_leak_test}
    }

def run_baseline_experiments() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Trains 3 algorithms across feature sets and evaluates on Val and Test."""
    set_seed(settings.split.random_state)
    train_df, val_df, test_df = load_and_split_data()

    y_train = train_df["label"].astype(int).values
    y_val = val_df["label"].astype(int).values
    y_test = test_df["label"].astype(int).values

    class_ratio = float((y_train == 0).sum() / (y_train == 1).sum())

    configs = prepare_feature_configurations(train_df, val_df, test_df)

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

    results = []

    for cfg_name, split_data in configs.items():
        logger.info(f"\n=================== Configuration: {cfg_name} ===================")
        X_tr = split_data["train"].fillna(0)
        X_va = split_data["val"].fillna(0)
        X_te = split_data["test"].fillna(0)

        for model_name, model in models.items():
            logger.info(f"Training {model_name} on {cfg_name}...")
            t0 = time.time()
            model.fit(X_tr, y_train)
            train_time = time.time() - t0

            # Val Evaluation
            val_probs = model.predict_proba(X_va)[:, 1]
            val_preds = (val_probs >= settings.models.operating_threshold).astype(int)

            # Test Evaluation
            test_probs = model.predict_proba(X_te)[:, 1]
            test_preds = (test_probs >= settings.models.operating_threshold).astype(int)

            metrics = {
                "feature_set": cfg_name,
                "model": model_name,
                "train_time_sec": round(train_time, 2),
                
                # Val metrics
                "val_pr_auc": float(average_precision_score(y_val, val_probs)),
                "val_roc_auc": float(roc_auc_score(y_val, val_probs)),
                "val_f1": float(f1_score(y_val, val_preds, zero_division=0)),
                "val_precision": float(precision_score(y_val, val_preds, zero_division=0)),
                "val_recall": float(recall_score(y_val, val_preds, zero_division=0)),
                "val_accuracy": float(accuracy_score(y_val, val_preds)),

                # Test metrics
                "test_pr_auc": float(average_precision_score(y_test, test_probs)),
                "test_roc_auc": float(roc_auc_score(y_test, test_probs)),
                "test_f1": float(f1_score(y_test, test_preds, zero_division=0)),
                "test_precision": float(precision_score(y_test, test_preds, zero_division=0)),
                "test_recall": float(recall_score(y_test, test_preds, zero_division=0)),
                "test_accuracy": float(accuracy_score(y_test, test_preds))
            }
            results.append(metrics)
            logger.info(
                f"{model_name:20s} | Val PR-AUC: {metrics['val_pr_auc']:.4f} | Test PR-AUC: {metrics['test_pr_auc']:.4f} | "
                f"Test F1: {metrics['test_f1']:.4f} | Test Recall: {metrics['test_recall']:.4f}"
            )

    results_df = pd.DataFrame(results)
    
    # Save results json
    reports_dir = Path("reports")
    reports_dir.mkdir(exist_ok=True)
    with open(reports_dir / "baseline_results.json", "w") as f:
        json.dump(results, f, indent=2)

    # Format output tables
    baseline_3x3 = results_df[results_df["feature_set"] != "Combined PromoShield (Naive Leaked)"]
    leakage_audit_comparison = results_df[results_df["feature_set"].str.contains("Combined")]

    return baseline_3x3, leakage_audit_comparison

if __name__ == "__main__":
    baseline_df, audit_df = run_baseline_experiments()
    print("\n--- 3x3 BASELINE MATRIX ---")
    print(baseline_df[["feature_set", "model", "val_pr_auc", "test_pr_auc", "val_f1", "test_f1", "test_roc_auc"]].round(4).to_string(index=False))

    print("\n--- LEAKAGE AUDIT COMPARISON (OOF vs Naive Leaked) ---")
    print(audit_df[["feature_set", "model", "val_pr_auc", "test_pr_auc", "val_f1", "test_f1"]].round(4).to_string(index=False))
