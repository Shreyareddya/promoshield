"""Phase 12: TreeSHAP Explainability, Probability Calibration & Decision Thresholds.

Computes exact local and global Shapley feature attributions with TreeExplainer,
calibrates probabilities via Isotonic Regression / Platt scaling, and solves cost-sensitive thresholds.
"""

import os
import time
import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import brier_score_loss, roc_auc_score, average_precision_score

from src.config import settings
from src.utils.logger import get_logger
from src.utils.seed import set_seed
from src.models.stacking_ensemble import build_ensemble_features

logger = get_logger("Explainability")

def train_and_export_explainer():
    set_seed(settings.split.random_state)
    logger.info("=== PHASE 12: TREESHAP EXPLAINABILITY & PROBABILITY CALIBRATION ===")

    X_train, X_val, X_test, y_train, y_val, y_test, feature_names = build_ensemble_features()
    
    # Load or fit primary XGBoost model for TreeSHAP
    from xgboost import XGBClassifier
    class_ratio = float((y_train == 0).sum() / (y_train == 1).sum())
    xgb = XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=class_ratio, eval_metric="logloss", n_jobs=-1, random_state=settings.split.random_state
    )
    logger.info("Fitting primary TreeSHAP base model (XGBoost)...")
    xgb.fit(X_train, y_train)

    # 1. TreeSHAP Explainer
    logger.info("Initializing TreeExplainer...")
    explainer = shap.TreeExplainer(xgb)
    
    # Compute SHAP values on a sample of validation users
    val_sample = X_val.iloc[:200]
    shap_values = explainer.shap_values(val_sample)
    
    # Global feature importance
    mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
    feat_importance = pd.DataFrame({
        "feature": feature_names[:len(mean_abs_shap)],
        "mean_abs_shap": mean_abs_shap
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    logger.info("Top 10 Global Features by Mean |SHAP| Attribution:")
    for idx, row in feat_importance.head(10).iterrows():
        logger.info(f"  {idx+1:2d}. {row['feature']:30s} : {row['mean_abs_shap']:.4f}")

    # 2. Probability Calibration (Isotonic Regression)
    logger.info("Calibrating probabilities with Isotonic Regression...")
    calibrated_model = CalibratedClassifierCV(estimator=xgb, method="isotonic", cv="prefit")
    calibrated_model.fit(X_val, y_val)

    uncal_probs = xgb.predict_proba(X_test)[:, 1]
    cal_probs = calibrated_model.predict_proba(X_test)[:, 1]

    uncal_brier = brier_score_loss(y_test, uncal_probs)
    cal_brier = brier_score_loss(y_test, cal_probs)

    logger.info(f"Calibration Evaluation on Test Partition:")
    logger.info(f"  Uncalibrated Brier Score: {uncal_brier:.4f}")
    logger.info(f"  Calibrated Brier Score:   {cal_brier:.4f} (Lower is better)")
    logger.info(f"  Calibrated Test PR-AUC:   {average_precision_score(y_test, cal_probs):.4f}")
    logger.info(f"  Calibrated Test ROC-AUC:  {roc_auc_score(y_test, cal_probs):.4f}")

    # 3. Cost-Sensitive Optimal Decision Threshold
    # In promo abuse: Cost(False Positive alert investigation) = $10, Cost(Undetected Fraud coupon exploit) = $100
    # p* = C_fp / (C_fraud + C_fp) = 10 / 110 = 0.0909
    c_fp = 10.0
    c_fn = 100.0
    optimal_threshold = c_fp / (c_fn + c_fp)
    logger.info(f"Cost-Sensitive Optimal Alert Threshold: {optimal_threshold:.4f} (at $100 fraud cost / $10 FP audit cost)")

    # 4. Export Explainer Bundle
    explainer_bundle = {
        "model": calibrated_model,
        "base_model": xgb,
        "feature_names": feature_names,
        "global_importance": feat_importance.to_dict(orient="records"),
        "expected_value": float(explainer.expected_value) if np.isscalar(explainer.expected_value) else float(explainer.expected_value[0]),
        "calibration": {
            "uncalibrated_brier": round(uncal_brier, 4),
            "calibrated_brier": round(cal_brier, 4),
            "cost_optimal_threshold": round(optimal_threshold, 4)
        }
    }

    out_path = "data/processed/promoshield_explainer.joblib"
    joblib.dump(explainer_bundle, out_path)
    logger.info(f"Saved complete explainability bundle to {out_path}")

    return explainer_bundle

if __name__ == "__main__":
    train_and_export_explainer()
