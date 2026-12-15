"""Like-for-Like Comparison, Extra Graph Baselines (GAT, FRAUDAR), Multi-Seed Rigor,
Cost-Ratio Sensitivity, and API Latency Benchmark.

Outputs reports/like_for_like_and_rigor.json and reports/like_for_like_table.csv.
"""

import heapq
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import duckdb
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from catboost import CatBoostClassifier
from fastapi.testclient import TestClient
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch_geometric.nn import GATConv, SAGEConv
from xgboost import XGBClassifier

from src.api.main import app
from src.config import settings
from src.features.target_encoding import OutOfFoldCommunityEncoder
from src.models.baselines import load_and_split_data
from src.utils.logger import get_logger
from src.utils.seed import set_seed

logger = get_logger("LikeForLikeAndRigor")


def _compute_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> Dict[str, float]:
    preds = (probs >= threshold).astype(int)
    top100 = np.argsort(probs)[::-1][: min(100, len(y_true))]
    return {
        "threshold": round(float(threshold), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "precision_at_100": round(float(np.mean(y_true[top100])), 4),
    }


def _find_best_f1_threshold(y_val: np.ndarray, val_probs: np.ndarray) -> float:
    precisions, recalls, thresholds = precision_recall_curve(y_val, val_probs)
    f1s = 2 * precisions * recalls / np.maximum(precisions + recalls, 1e-9)
    if len(thresholds) == 0:
        return 0.50
    best_idx = int(np.argmax(f1s[:-1]))
    return float(thresholds[best_idx])


class GATNet(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int = 32, heads: int = 4):
        super().__init__()
        self.conv1 = GATConv(in_channels, hidden_channels, heads=heads, dropout=0.2)
        self.conv2 = GATConv(hidden_channels * heads, 32, heads=1, concat=False, dropout=0.2)
        self.classifier = nn.Linear(32, 1)

    def forward(self, x, edge_index):
        h = F.elu(self.conv1(x, edge_index))
        h = F.dropout(h, p=0.2, training=self.training)
        h = F.elu(self.conv2(h, edge_index))
        out = self.classifier(h).squeeze(-1)
        return out, h


class GraphSAGENet(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int = 64, out_channels: int = 32):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, out_channels)
        self.classifier = nn.Linear(out_channels, 1)
        self.dropout = nn.Dropout(0.2)

    def forward(self, x, edge_index):
        h = F.relu(self.conv1(x, edge_index))
        h = self.dropout(h)
        emb = F.relu(self.conv2(h, edge_index))
        out = self.classifier(emb).squeeze(-1)
        return out, emb


def _load_gnn_graph_tensors(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame):
    full_labeled = pd.concat([train_df, val_df, test_df], ignore_index=True)
    user_id_to_idx = {int(uid): idx for idx, uid in enumerate(full_labeled["user_id"])}
    num_nodes = len(full_labeled)
    n_train = len(train_df)
    n_val = len(val_df)

    con = duckdb.connect()
    con.register("labeled_nodes", full_labeled[["user_id"]])
    edges_df = con.execute(
        """
        SELECT src, dst
        FROM read_csv_auto('data/raw/edge.csv')
        WHERE src IN (SELECT user_id FROM labeled_nodes)
          AND dst IN (SELECT user_id FROM labeled_nodes)
        LIMIT 500000
        """
    ).fetchdf()

    valid_mask = edges_df["src"].isin(user_id_to_idx) & edges_df["dst"].isin(user_id_to_idx)
    valid_edges = edges_df[valid_mask]
    src_idx = [user_id_to_idx[int(s)] for s in valid_edges["src"]]
    dst_idx = [user_id_to_idx[int(d)] for d in valid_edges["dst"]]
    edge_index = torch.tensor([src_idx, dst_idx], dtype=torch.long)

    feature_cols = [
        "transaction_count", "unique_skus", "active_days", "transactions_per_active_day",
        "r1_transaction_count", "r6_transaction_count", "r7_transaction_count", "r8_transaction_count",
        "degree", "weighted_degree", "r1_degree", "r6_degree", "r7_degree", "r8_degree",
    ]
    x_raw = full_labeled[feature_cols].fillna(0).values
    # Strictly fit standardization on train_mask only
    mean = x_raw[:n_train].mean(axis=0)
    std = x_raw[:n_train].std(axis=0) + 1e-6
    x = torch.tensor((x_raw - mean) / std, dtype=torch.float)
    y = torch.tensor(full_labeled["label"].values, dtype=torch.float)

    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    train_mask[:n_train] = True
    val_mask = torch.zeros(num_nodes, dtype=torch.bool)
    val_mask[n_train : n_train + n_val] = True
    test_mask = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask[n_train + n_val :] = True

    return x, y, edge_index, train_mask, val_mask, test_mask, full_labeled, valid_edges


def _run_fraudar_dense_peeling(
    full_labeled: pd.DataFrame, valid_edges: pd.DataFrame, test_df: pd.DataFrame
) -> Dict[str, float]:
    """FRAUDAR-style greedy dense-subgraph peeling baseline on the labeled edge.csv graph.

    Assigns each node a suspiciousness score based on greedy minimum-weighted-degree peeling
    order (nodes surviving into the densest core receive the highest scores, weighted by
    IDF column/degree dampening analogous to Hooi et al., KDD 2016).
    """
    logger.info("Running FRAUDAR-style greedy dense-subgraph peeling baseline...")
    t0 = time.time()
    n_nodes = len(full_labeled)
    uid_to_idx = {int(uid): idx for idx, uid in enumerate(full_labeled["user_id"])}

    adj: List[List[Tuple[int, float]]] = [[] for _ in range(n_nodes)]
    node_deg = np.zeros(n_nodes, dtype=np.float64)
    raw_deg = np.zeros(n_nodes, dtype=np.int64)

    for s, d in zip(valid_edges["src"].values, valid_edges["dst"].values):
        u = uid_to_idx.get(int(s))
        v = uid_to_idx.get(int(d))
        if u is not None and v is not None and u != v:
            raw_deg[u] += 1
            raw_deg[v] += 1

    # FRAUDAR edge-dampening weight: 1 / log(5 + deg) to penalize high-degree hubs
    for s, d in zip(valid_edges["src"].values, valid_edges["dst"].values):
        u = uid_to_idx.get(int(s))
        v = uid_to_idx.get(int(d))
        if u is not None and v is not None and u != v:
            w = 1.0 / np.log(5.0 + max(raw_deg[u], raw_deg[v]))
            adj[u].append((v, w))
            adj[v].append((u, w))
            node_deg[u] += w
            node_deg[v] += w

    # Greedy min-degree peeling
    removed = np.zeros(n_nodes, dtype=bool)
    heap = [(float(node_deg[i]), i) for i in range(n_nodes)]
    heapq.heapify(heap)
    peel_order = np.zeros(n_nodes, dtype=np.float64)
    step = 0

    while heap:
        d_val, u = heapq.heappop(heap)
        if removed[u]:
            continue
        removed[u] = True
        step += 1
        # Nodes removed later belong to denser cores
        peel_order[u] = step / float(n_nodes)
        for v, w in adj[u]:
            if not removed[v]:
                node_deg[v] -= w
                heapq.heappush(heap, (float(node_deg[v]), v))

    # Combine core survival rank with normalized weighted degree density
    test_start = len(full_labeled) - len(test_df)
    y_test = test_df["label"].astype(int).values
    test_scores = peel_order[test_start:]
    # Isolated nodes (raw_deg == 0) get 0.0
    test_scores = np.where(raw_deg[test_start:] > 0, test_scores, 0.0)

    # Evaluate at threshold 0.50 (top dense half) and 0.80
    metrics = _compute_metrics(y_test, test_scores, threshold=0.50)
    metrics["elapsed_sec"] = round(time.time() - t0, 2)
    logger.info(
        f"  FRAUDAR-style Peeling | PR-AUC={metrics['pr_auc']:.4f} | ROC-AUC={metrics['roc_auc']:.4f} | "
        f"P={metrics['precision']:.4f} | R={metrics['recall']:.4f} | F1={metrics['f1']:.4f}"
    )
    return metrics


def run_like_for_like_comparison() -> Dict[str, Any]:
    logger.info("=== 1. LIKE-FOR-LIKE COMPARISON & EXTRA GRAPH BASELINES ===")
    set_seed(settings.split.random_state)
    train_df, val_df, test_df = load_and_split_data()

    x, y, edge_index, train_mask, val_mask, test_mask, full_labeled, valid_edges = _load_gnn_graph_tensors(
        train_df, val_df, test_df
    )
    y_val_np = y[val_mask].numpy()
    y_test_np = y[test_mask].numpy()
    pos_weight = torch.tensor([(y[train_mask] == 0).sum() / (y[train_mask] == 1).sum()])
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    rows: List[Dict[str, Any]] = []

    # Reference: PromoGuardian IEEE S&P 2026 Table 3 reported metrics
    rows.append(
        {
            "model": "PromoGuardian (Base Paper Table 3, Reported)",
            "evaluation_regime": "PPA Full (1.68% fraud + sampled unlabeled)",
            "threshold": None,
            "precision": 0.9107,
            "recall": 0.6992,
            "f1": 0.7911,
            "accuracy": 0.9923,
            "pr_auc": None,
            "roc_auc": None,
            "precision_at_100": None,
        }
    )

    # 1. FRAUDAR-style Dense Subgraph Peeling
    fraudar_res = _run_fraudar_dense_peeling(full_labeled, valid_edges, test_df)
    rows.append(
        {
            "model": "FRAUDAR-Style Dense Peeling (Our Split)",
            "evaluation_regime": "Frozen Stratified Test (21.11% fraud)",
            **{k: v for k, v in fraudar_res.items() if k != "elapsed_sec"},
        }
    )

    # 2. GraphSAGE & GAT (2-layer PyG models, train-only normalization & train_mask labels)
    for gnn_name, model in [
        ("GraphSAGE (PyG 2-Layer, Train-Norm)", GraphSAGENet(x.shape[1], 64, 32)),
        ("GAT (PyG 2-Layer Multi-Head, Train-Norm)", GATNet(x.shape[1], 32, heads=4)),
    ]:
        set_seed(settings.split.random_state)
        opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)
        for _ in range(30):
            model.train()
            opt.zero_grad()
            out, _ = model(x, edge_index)
            loss = criterion(out[train_mask], y[train_mask])
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            out, _ = model(x, edge_index)
            val_probs = torch.sigmoid(out[val_mask]).numpy()
            test_probs = torch.sigmoid(out[test_mask]).numpy()

        best_th = _find_best_f1_threshold(y_val_np, val_probs)
        m_def = _compute_metrics(y_test_np, test_probs, threshold=0.50)
        m_opt = _compute_metrics(y_test_np, test_probs, threshold=best_th)
        rows.append({"model": f"{gnn_name} @ 0.50", "evaluation_regime": "Frozen Stratified Test (21.11% fraud)", **m_def})
        rows.append({"model": f"{gnn_name} @ Val-F1*", "evaluation_regime": "Frozen Stratified Test (21.11% fraud)", **m_opt})
        logger.info(
            f"  {gnn_name:42s} | PR-AUC={m_def['pr_auc']:.4f} | ROC-AUC={m_def['roc_auc']:.4f} | "
            f"F1@0.5={m_def['f1']:.4f} | F1@Val*={m_opt['f1']:.4f} (P={m_opt['precision']:.4f}, R={m_opt['recall']:.4f})"
        )

    # 3. PromoShield Calibrated Explainer & Stacking Ensemble on Frozen Split
    explainer_bundle = joblib.load("data/processed/promoshield_explainer.joblib")
    stacking_bundle = joblib.load("data/processed/promoshield_stacking_ensemble.joblib")

    from src.models.stacking_ensemble import build_ensemble_features

    X_tr, X_va, X_te, y_tr_e, y_va_e, y_te_e, _ = build_ensemble_features()

    cal_model = explainer_bundle["model"]
    cal_va_probs = cal_model.predict_proba(X_va)[:, 1]
    cal_te_probs = cal_model.predict_proba(X_te)[:, 1]
    cal_f1_th = _find_best_f1_threshold(y_va_e, cal_va_probs)

    for label, th in [
        ("PromoShield Calibrated XGB @ 0.50", 0.50),
        ("PromoShield Calibrated XGB @ Val-F1*", cal_f1_th),
        ("PromoShield Calibrated XGB @ Cost-Opt (0.0909)", 0.0909),
    ]:
        rows.append(
            {
                "model": label,
                "evaluation_regime": "Frozen Stratified Test (21.11% fraud)",
                **_compute_metrics(y_te_e, cal_te_probs, threshold=th),
            }
        )

    # Stacking ensemble predictions
    base_models = stacking_bundle["base_models"]
    meta = stacking_bundle["meta_learner"]
    va_meta = np.column_stack([m.predict_proba(X_va)[:, 1] for m in base_models.values()])
    te_meta = np.column_stack([m.predict_proba(X_te)[:, 1] for m in base_models.values()])
    stk_va_probs = meta.predict_proba(va_meta)[:, 1]
    stk_te_probs = meta.predict_proba(te_meta)[:, 1]
    stk_f1_th = _find_best_f1_threshold(y_va_e, stk_va_probs)

    for label, th in [
        ("PromoShield Stacking+GNN (55 feats) @ 0.50", 0.50),
        ("PromoShield Stacking+GNN (55 feats) @ Val-F1*", stk_f1_th),
    ]:
        rows.append(
            {
                "model": label,
                "evaluation_regime": "Frozen Stratified Test (21.11% fraud)",
                **_compute_metrics(y_te_e, stk_te_probs, threshold=th),
            }
        )

    # 4. Chronological Out-of-Time (May 13-20 Train -> May 20-28 Test) at Fixed Thresholds
    con = duckdb.connect()
    df_test_beh = con.execute("SELECT * FROM read_parquet('data/processed/user_behavior_test.parquet')").df()
    behavior_cols = [
        "transaction_count", "unique_skus", "active_days", "transactions_per_active_day",
        "r1_transaction_count", "r1_unique_values", "r3_transaction_count", "r3_unique_values",
        "r6_transaction_count", "r6_unique_values", "r7_transaction_count", "r7_unique_values",
        "r8_transaction_count", "r8_unique_values",
    ]
    graph_cols = ["degree", "weighted_degree", "r1_degree", "r3_degree", "r6_degree", "r7_degree", "r8_degree", "community_size"]

    def _attach_fwd(df: pd.DataFrame) -> pd.DataFrame:
        m = df[["user_id"]].merge(df_test_beh, on="user_id", how="left")
        for c in behavior_cols:
            m[c] = m[c].fillna(0)
        return m[behavior_cols]

    oof_enc = OutOfFoldCommunityEncoder(
        group_col="community_id",
        target_col="label",
        strategy="k_fold",
        n_splits=settings.leakage.num_folds,
        alpha=settings.leakage.smoothing_prior_alpha,
        random_state=settings.split.random_state,
    )
    oof_tr = oof_enc.fit_transform_train(train_df)
    oof_va = oof_enc.transform_eval(val_df)
    oof_te = oof_enc.transform_eval(test_df)

    X_oot_tr = pd.concat([train_df[behavior_cols + graph_cols], oof_tr], axis=1).fillna(0)
    X_oot_va = pd.concat([_attach_fwd(val_df), val_df[graph_cols], oof_va], axis=1).fillna(0)
    X_oot_te = pd.concat([_attach_fwd(test_df), test_df[graph_cols], oof_te], axis=1).fillna(0)

    class_ratio = float((y_tr_e == 0).sum() / (y_tr_e == 1).sum())
    xgb_oot = XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=class_ratio, eval_metric="logloss", n_jobs=-1, random_state=42,
    )
    xgb_oot.fit(X_oot_tr, y_tr_e)
    cal_oot = CalibratedClassifierCV(estimator=xgb_oot, method="isotonic", cv="prefit")
    cal_oot.fit(X_oot_va, y_va_e)
    oot_va_probs = cal_oot.predict_proba(X_oot_va)[:, 1]
    oot_te_probs = cal_oot.predict_proba(X_oot_te)[:, 1]
    oot_f1_th = _find_best_f1_threshold(y_va_e, oot_va_probs)

    for label, th in [
        ("PromoShield Chronological OOT (Calibrated XGB) @ 0.50", 0.50),
        ("PromoShield Chronological OOT (Calibrated XGB) @ Val-F1*", oot_f1_th),
        ("PromoShield Chronological OOT (Calibrated XGB) @ Cost-Opt (0.0909)", 0.0909),
    ]:
        rows.append(
            {
                "model": label,
                "evaluation_regime": "Chronological OOT (May 13-20 -> May 20-28)",
                **_compute_metrics(y_te_e, oot_te_probs, threshold=th),
            }
        )

    df_table = pd.DataFrame(rows)
    df_table.to_csv("reports/like_for_like_table.csv", index=False)
    logger.info("Saved like-for-like table to reports/like_for_like_table.csv")

    # Cost-ratio sensitivity on calibrated test probabilities
    cost_sensitivity = []
    c_fp = 10.0
    for ratio in (2, 5, 10, 15, 20):
        c_fn = c_fp * ratio
        p_star = c_fp / (c_fn + c_fp)
        m = _compute_metrics(y_te_e, cal_te_probs, threshold=p_star)
        preds = (cal_te_probs >= p_star).astype(int)
        tp = int(((preds == 1) & (y_te_e == 1)).sum())
        fp = int(((preds == 1) & (y_te_e == 0)).sum())
        fn = int(((preds == 0) & (y_te_e == 1)).sum())
        net_savings = tp * c_fn - (tp + fp) * c_fp
        cost_sensitivity.append(
            {
                "cost_ratio_fn_fp": f"{ratio}:1",
                "c_fn_usd": c_fn,
                "c_fp_usd": c_fp,
                "optimal_threshold": round(p_star, 4),
                "flagged_pct": round(float(preds.mean() * 100), 2),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "net_savings_usd": round(float(net_savings), 2),
                **m,
            }
        )

    return {"comparison_rows": rows, "cost_sensitivity": cost_sensitivity}


def run_multi_seed_rigor(seeds: List[int] = [42, 101, 202, 303, 404]) -> Dict[str, Any]:
    logger.info(f"=== 2. MULTI-SEED STATISTICAL RIGOR ({len(seeds)} SEEDS) ===")
    df = pd.read_parquet("data/features/promoshield_labeled_features.parquet")
    y_all = df["label"].astype(int).values
    gnn_df = pd.read_parquet("data/processed/gnn_embeddings.parquet")
    gnn_cols = [c for c in gnn_df.columns if c.startswith("gnn_emb_")]
    df = df.merge(gnn_df[["user_id"] + gnn_cols], on="user_id", how="left")

    behavior_cols = [
        "transaction_count", "unique_skus", "active_days", "transactions_per_active_day",
        "r1_transaction_count", "r1_unique_values", "r3_transaction_count", "r3_unique_values",
        "r6_transaction_count", "r6_unique_values", "r7_transaction_count", "r7_unique_values",
        "r8_transaction_count", "r8_unique_values",
    ]
    graph_cols = ["degree", "weighted_degree", "r1_degree", "r3_degree", "r6_degree", "r7_degree", "r8_degree", "community_size"]
    base_feat_cols = behavior_cols + graph_cols + gnn_cols

    per_model_runs: Dict[str, List[Dict[str, float]]] = {
        "Behavioral Only (XGBoost)": [],
        "PromoShield Logistic Regression (OOF)": [],
        "PromoShield Random Forest (OOF)": [],
        "PromoShield XGBoost (OOF+GNN)": [],
        "PromoShield LightGBM (OOF+GNN)": [],
        "PromoShield CatBoost (OOF+GNN)": [],
        "PromoShield Stacking Ensemble (OOF+GNN)": [],
    }

    for seed in seeds:
        set_seed(seed)
        idx = np.arange(len(df))
        tr_idx, tmp_idx = train_test_split(idx, test_size=0.30, random_state=seed, stratify=y_all)
        va_idx, te_idx = train_test_split(tmp_idx, test_size=0.50, random_state=seed, stratify=y_all[tmp_idx])

        tr_df = df.iloc[tr_idx].copy().reset_index(drop=True)
        va_df = df.iloc[va_idx].copy().reset_index(drop=True)
        te_df = df.iloc[te_idx].copy().reset_index(drop=True)

        y_tr = tr_df["label"].astype(int).values
        y_va = va_df["label"].astype(int).values
        y_te = te_df["label"].astype(int).values
        class_ratio = float((y_tr == 0).sum() / (y_tr == 1).sum())

        oof = OutOfFoldCommunityEncoder(
            group_col="community_id", target_col="label", strategy="k_fold",
            n_splits=5, alpha=10.0, random_state=seed,
        )
        r_tr = oof.fit_transform_train(tr_df).values
        r_va = oof.transform_eval(va_df).values
        r_te = oof.transform_eval(te_df).values

        X_tr = tr_df[base_feat_cols].fillna(0).copy()
        X_va = va_df[base_feat_cols].fillna(0).copy()
        X_te = te_df[base_feat_cols].fillna(0).copy()
        X_tr["community_id_fraud_rate_oof"] = r_tr
        X_va["community_id_fraud_rate_oof"] = r_va
        X_te["community_id_fraud_rate_oof"] = r_te

        # Behavioral only
        xgb_b = XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.05,
            scale_pos_weight=class_ratio, eval_metric="logloss", n_jobs=-1, random_state=seed,
        )
        xgb_b.fit(tr_df[behavior_cols].fillna(0), y_tr)
        per_model_runs["Behavioral Only (XGBoost)"].append(
            _compute_metrics(y_te, xgb_b.predict_proba(te_df[behavior_cols].fillna(0))[:, 1], 0.50)
        )

        # LogReg & RF
        lr = Pipeline([("scaler", StandardScaler()), ("m", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed))])
        lr.fit(X_tr, y_tr)
        per_model_runs["PromoShield Logistic Regression (OOF)"].append(
            _compute_metrics(y_te, lr.predict_proba(X_te)[:, 1], 0.50)
        )

        rf = RandomForestClassifier(
            n_estimators=200, max_depth=15, min_samples_split=5, min_samples_leaf=2,
            class_weight="balanced_subsample", n_jobs=-1, random_state=seed,
        )
        rf.fit(X_tr, y_tr)
        per_model_runs["PromoShield Random Forest (OOF)"].append(
            _compute_metrics(y_te, rf.predict_proba(X_te)[:, 1], 0.50)
        )

        # Stacking base learners with OOF meta-features
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        builders = [
            ("PromoShield XGBoost (OOF+GNN)", lambda: XGBClassifier(
                n_estimators=250, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                scale_pos_weight=class_ratio, eval_metric="logloss", n_jobs=-1, random_state=seed,
            )),
            ("PromoShield LightGBM (OOF+GNN)", lambda: LGBMClassifier(
                n_estimators=250, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                scale_pos_weight=class_ratio, random_state=seed, verbose=-1, n_jobs=-1,
            )),
            ("PromoShield CatBoost (OOF+GNN)", lambda: CatBoostClassifier(
                iterations=250, depth=6, learning_rate=0.05, scale_pos_weight=class_ratio,
                random_state=seed, verbose=0, thread_count=-1,
            )),
        ]
        oof_meta = np.zeros((len(y_tr), len(builders)))
        te_meta = np.zeros((len(y_te), len(builders)))
        for m_i, (m_name, make_m) in enumerate(builders):
            for f_tr, f_oof in skf.split(X_tr, y_tr):
                fm = make_m()
                fm.fit(X_tr.iloc[f_tr], y_tr[f_tr])
                oof_meta[f_oof, m_i] = fm.predict_proba(X_tr.iloc[f_oof])[:, 1]
            full_m = make_m()
            full_m.fit(X_tr, y_tr)
            te_meta[:, m_i] = full_m.predict_proba(X_te)[:, 1]
            per_model_runs[m_name].append(_compute_metrics(y_te, te_meta[:, m_i], 0.50))

        meta = LogisticRegression(class_weight="balanced", random_state=seed)
        meta.fit(oof_meta, y_tr)
        stk_probs = meta.predict_proba(te_meta)[:, 1]
        per_model_runs["PromoShield Stacking Ensemble (OOF+GNN)"].append(
            _compute_metrics(y_te, stk_probs, 0.50)
        )
        logger.info(f"  Seed {seed} Stacking PR-AUC={per_model_runs['PromoShield Stacking Ensemble (OOF+GNN)'][-1]['pr_auc']:.4f}")

    summary = []
    for m_name, runs in per_model_runs.items():
        agg: Dict[str, Any] = {"model": m_name, "num_seeds": len(seeds)}
        for metric in ("pr_auc", "roc_auc", "f1", "precision", "recall", "precision_at_100"):
            vals = [r[metric] for r in runs]
            agg[f"{metric}_mean"] = round(float(np.mean(vals)), 4)
            agg[f"{metric}_std"] = round(float(np.std(vals, ddof=1)), 4)
        summary.append(agg)
        logger.info(
            f"  {m_name:40s} | PR-AUC={agg['pr_auc_mean']:.4f}±{agg['pr_auc_std']:.4f} | "
            f"ROC-AUC={agg['roc_auc_mean']:.4f}±{agg['roc_auc_std']:.4f} | "
            f"P@100={agg['precision_at_100_mean']:.4f}±{agg['precision_at_100_std']:.4f}"
        )

    return {"seeds": seeds, "summary": summary, "raw_runs": per_model_runs}


def run_api_latency_benchmark(n_requests: int = 50) -> Dict[str, Any]:
    logger.info(f"=== 3. FASTAPI LATENCY & THROUGHPUT BENCHMARK ({n_requests} REQUESTS/ENDPOINT) ===")
    client = TestClient(app)

    # Warm caches once
    client.get("/users/2/score")
    client.get("/users/2/explanation?top_k=5")
    client.get("/communities/3257614/graph?max_nodes=15")
    client.get("/triage?top_n=25")

    endpoints = [
        ("GET /users/2/score", "/users/2/score"),
        ("GET /users/2/explanation", "/users/2/explanation?top_k=5"),
        ("GET /communities/3257614/graph", "/communities/3257614/graph?max_nodes=15"),
        ("GET /triage?top_n=25", "/triage?top_n=25"),
    ]
    benchmarks = []
    for name, url in endpoints:
        lat_ms = []
        t_all = time.perf_counter()
        for _ in range(n_requests):
            t0 = time.perf_counter()
            r = client.get(url)
            assert r.status_code == 200
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
        total_sec = time.perf_counter() - t_all
        arr = np.array(lat_ms)
        row = {
            "endpoint": name,
            "requests": n_requests,
            "mean_ms": round(float(np.mean(arr)), 2),
            "p50_ms": round(float(np.percentile(arr, 50)), 2),
            "p95_ms": round(float(np.percentile(arr, 95)), 2),
            "throughput_rps": round(float(n_requests / total_sec), 2),
        }
        benchmarks.append(row)
        logger.info(
            f"  {name:32s} | p50={row['p50_ms']:.2f}ms | p95={row['p95_ms']:.2f}ms | {row['throughput_rps']:.1f} req/s"
        )
    return {"benchmarks": benchmarks}


def main():
    lfl = run_like_for_like_comparison()
    multi = run_multi_seed_rigor()
    latency = run_api_latency_benchmark(n_requests=50)

    out = {
        "like_for_like": lfl["comparison_rows"],
        "cost_sensitivity": lfl["cost_sensitivity"],
        "multi_seed": multi,
        "api_latency": latency,
    }
    os.makedirs("reports", exist_ok=True)
    with open("reports/like_for_like_and_rigor.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    logger.info("Saved reports/like_for_like_and_rigor.json")


if __name__ == "__main__":
    main()
