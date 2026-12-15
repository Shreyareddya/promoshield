"""Phase 11: Stacking Classifier Ensemble (XGBoost + LightGBM + CatBoost).

Combines gradient boosted decision trees and GNN structural embeddings with a meta-learner,
generating an ensemble for promotion abuse detection.
"""

import os
import time
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Tuple

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score, average_precision_score, accuracy_score, f1_score
)
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

from src.config import settings
from src.utils.logger import get_logger
from src.utils.seed import set_seed
from src.features.target_encoding import OutOfFoldCommunityEncoder
from src.models.baselines import load_and_split_data
from src.eval.run_graph_baselines_comparison import compute_precision_at_k

logger = get_logger("StackingEnsemble")

def build_ensemble_features():
    train_df, val_df, test_df = load_and_split_data()
    y_train = train_df["label"].astype(int).values
    y_val = val_df["label"].astype(int).values
    y_test = test_df["label"].astype(int).values

    behavior_cols = [
        "transaction_count", "unique_skus", "active_days", "transactions_per_active_day",
        "r1_transaction_count", "r1_unique_values", "r3_transaction_count", "r3_unique_values",
        "r6_transaction_count", "r6_unique_values", "r7_transaction_count", "r7_unique_values",
        "r8_transaction_count", "r8_unique_values"
    ]
    graph_cols = ["degree", "weighted_degree", "r1_degree", "r3_degree", "r6_degree", "r7_degree", "r8_degree"]
    comm_cols = ["community_size"]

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

    X_tr = pd.concat([train_df[behavior_cols + graph_cols + comm_cols], edge_oof_tr], axis=1)
    X_va = pd.concat([val_df[behavior_cols + graph_cols + comm_cols], edge_oof_va], axis=1)
    X_te = pd.concat([test_df[behavior_cols + graph_cols + comm_cols], edge_oof_te], axis=1)

    # Attach GNN embeddings if available
    gnn_path = "data/processed/gnn_embeddings.parquet"
    if os.path.exists(gnn_path):
        logger.info(f"Attaching GNN embeddings from {gnn_path}...")
        df_gnn = pd.read_parquet(gnn_path)
        gnn_cols = [c for c in df_gnn.columns if c.startswith("gnn_emb_")]
        
        def merge_gnn(split_df, feature_df):
            m = split_df[["user_id"]].merge(df_gnn, on="user_id", how="left")
            return pd.concat([feature_df, m[gnn_cols].fillna(0)], axis=1)

        X_tr = merge_gnn(train_df, X_tr)
        X_va = merge_gnn(val_df, X_va)
        X_te = merge_gnn(test_df, X_te)

    return X_tr, X_va, X_te, y_train, y_val, y_test, list(X_tr.columns)

def train_stacking_ensemble():
    set_seed(settings.split.random_state)
    logger.info("=== PHASE 11: STACKING CLASSIFIER ENSEMBLE TRAINING ===")

    X_train, X_val, X_test, y_train, y_val, y_test, feature_names = build_ensemble_features()
    class_ratio = float((y_train == 0).sum() / (y_train == 1).sum())

    base_models = {
        "XGBoost": XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=class_ratio, eval_metric="logloss", n_jobs=-1, random_state=settings.split.random_state
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=class_ratio, random_state=settings.split.random_state, verbose=-1, n_jobs=-1
        ),
        "CatBoost": CatBoostClassifier(
            iterations=300, depth=6, learning_rate=0.05, scale_pos_weight=class_ratio,
            random_state=settings.split.random_state, verbose=0, thread_count=-1
        )
    }

    # Generate Out-of-Fold training probabilities for the meta-learner
    logger.info("Generating K-Fold Out-of-Fold base predictions for meta-learner...")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=settings.split.random_state)
    
    oof_train_preds = np.zeros((len(y_train), len(base_models)))
    val_preds = np.zeros((len(y_val), len(base_models)))
    test_preds = np.zeros((len(y_test), len(base_models)))

    fitted_base_models = {}

    for m_idx, (name, model) in enumerate(base_models.items()):
        logger.info(f"Cross-validating base model: {name}...")
        t0 = time.time()
        
        # OOF predictions
        for train_fold_idx, oof_fold_idx in skf.split(X_train, y_train):
            X_f_tr, y_f_tr = X_train.iloc[train_fold_idx], y_train[train_fold_idx]
            X_f_oof = X_train.iloc[oof_fold_idx]
            
            fold_model = joblib.load(joblib.dump(model, "data/processed/temp_model.joblib")[0]) if os.path.exists("data/processed/temp_model.joblib") else model
            fold_model.fit(X_f_tr, y_f_tr)
            oof_train_preds[oof_fold_idx, m_idx] = fold_model.predict_proba(X_f_oof)[:, 1]

        # Fit on full training set for evaluation
        model.fit(X_train, y_train)
        val_preds[:, m_idx] = model.predict_proba(X_val)[:, 1]
        test_preds[:, m_idx] = model.predict_proba(X_test)[:, 1]
        fitted_base_models[name] = model

        base_val_pr = average_precision_score(y_val, val_preds[:, m_idx])
        base_test_pr = average_precision_score(y_test, test_preds[:, m_idx])
        logger.info(f"{name} fitted in {time.time()-t0:.1f}s | Val PR-AUC: {base_val_pr:.4f} | Test PR-AUC: {base_test_pr:.4f}")

    # Train Meta-Learner (Logistic Regression) on OOF predictions
    logger.info("Training Meta-Learner on Out-of-Fold predictions...")
    meta_learner = LogisticRegression(class_weight="balanced", random_state=settings.split.random_state)
    meta_learner.fit(oof_train_preds, y_train)

    ensemble_val_probs = meta_learner.predict_proba(val_preds)[:, 1]
    ensemble_test_probs = meta_learner.predict_proba(test_preds)[:, 1]

    val_pr_auc = average_precision_score(y_val, ensemble_val_probs)
    test_pr_auc = average_precision_score(y_test, ensemble_test_probs)
    val_roc_auc = roc_auc_score(y_val, ensemble_val_probs)
    test_roc_auc = roc_auc_score(y_test, ensemble_test_probs)
    test_acc = accuracy_score(y_test, (ensemble_test_probs >= 0.5).astype(int))
    test_f1 = f1_score(y_test, (ensemble_test_probs >= 0.5).astype(int), zero_division=0)
    test_p100 = compute_precision_at_k(y_test, ensemble_test_probs, 100)
    test_p500 = compute_precision_at_k(y_test, ensemble_test_probs, 500)

    logger.info("=" * 80)
    logger.info("STACKING ENSEMBLE EVALUATION RESULTS:")
    logger.info(f"  Val PR-AUC:     {val_pr_auc:.4f}")
    logger.info(f"  Test PR-AUC:    {test_pr_auc:.4f}")
    logger.info(f"  Val ROC-AUC:    {val_roc_auc:.4f}")
    logger.info(f"  Test ROC-AUC:   {test_roc_auc:.4f}")
    logger.info(f"  Test Accuracy:  {test_acc:.4f}")
    logger.info(f"  Test F1-Score:  {test_f1:.4f}")
    logger.info(f"  Precision@100:  {test_p100:.2%}")
    logger.info(f"  Precision@500:  {test_p500:.2%}")
    logger.info("=" * 80)

    # Save ensemble bundle
    ensemble_bundle = {
        "base_models": fitted_base_models,
        "meta_learner": meta_learner,
        "feature_names": feature_names,
        "metrics": {
            "val_pr_auc": round(val_pr_auc, 4),
            "test_pr_auc": round(test_pr_auc, 4),
            "val_roc_auc": round(val_roc_auc, 4),
            "test_roc_auc": round(test_roc_auc, 4),
            "test_accuracy": round(test_acc, 4),
            "test_f1": round(test_f1, 4),
            "precision_at_100": round(test_p100, 4),
            "precision_at_500": round(test_p500, 4)
        }
    }
    out_file = "data/processed/promoshield_stacking_ensemble.joblib"
    joblib.dump(ensemble_bundle, out_file)
    logger.info(f"Saved full stacking ensemble model bundle to {out_file}")

    return ensemble_bundle

if __name__ == "__main__":
    train_stacking_ensemble()
