"""Label-Construction Bias Check, Small-Group Recall, and Graph Weighting/Cap Ablations.

Addresses PromoGuardian (IEEE S&P 2026) reviewer/panel comparisons:
1. Label-construction bias check: compares Full edge.csv vs No-r4 (Retail Store removed)
   to verify how much predictive signal remains without retail-store heuristic clustering.
2. Small-group recall (<10 members vs >=10 members), directly comparable to
   PromoGuardian Section 6.3 (where 85% of false negatives come from groups <10).
3. Relation weighting ablation (IDF weighting vs PromoGuardian same-day co-occurrence w_ij)
   and group-size cap sensitivity (10 vs 25 vs 50) on context-scoped order_train edges.
"""

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import community as community_louvain
import duckdb
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from xgboost import XGBClassifier

from src.config import settings
from src.features.target_encoding import OutOfFoldCommunityEncoder
from src.models.baselines import load_and_split_data
from src.utils.logger import get_logger
from src.utils.seed import set_seed

logger = get_logger("LabelBiasAndGraphAblations")


def _evaluate_binary_predictions(
    y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.50
) -> Dict[str, float]:
    preds = (probs >= threshold).astype(int)
    top100 = np.argsort(probs)[::-1][: min(100, len(y_true))]
    return {
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "precision_at_100": round(float(np.mean(y_true[top100])), 4),
    }


def run_no_r4_label_bias_ablation(
    train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame
) -> Dict[str, Any]:
    """Tests whether removing r4 (Retail Store) collapses performance due to label-sampling bias."""
    logger.info("=== 1. LABEL-CONSTRUCTION BIAS CHECK (FULL vs. NO-r4 GRAPH) ===")
    t0 = time.time()

    all_labeled = pd.concat([train_df, val_df, test_df], ignore_index=True)
    labeled_uids = all_labeled[["user_id"]].drop_duplicates()

    con = duckdb.connect()
    con.execute(f"SET memory_limit='{settings.duckdb_memory_limit}'")
    con.register("labeled_uids_tbl", labeled_uids)

    # Pull all per-relation degrees from user_stats.parquet (contains r1_deg..r8_deg across 3.27M users)
    deg_df = con.execute(
        """
        SELECT
            u.id AS user_id,
            u.degree,
            u.r1_deg, u.r2_deg, u.r3_deg, u.r4_deg,
            u.r5_deg, u.r6_deg, u.r7_deg, u.r8_deg,
            (u.r1_deg + u.r2_deg + u.r3_deg + u.r5_deg + u.r6_deg + u.r7_deg + u.r8_deg) AS degree_no_r4
        FROM read_parquet('promo_dashboard/data/user_stats.parquet') u
        INNER JOIN labeled_uids_tbl l ON u.id = l.user_id
        """
    ).fetchdf()

    # Recompute Louvain communities on the labeled-user subgraph WITH r4 vs WITHOUT r4
    edges_full = con.execute(
        """
        SELECT
            e.src, e.dst,
            (e.r1_score + e.r2_score + e.r3_score + e.r4_score + e.r5_score + e.r6_score + e.r7_score + e.r8_score) AS w_full,
            (e.r1_score + e.r2_score + e.r3_score + e.r5_score + e.r6_score + e.r7_score + e.r8_score) AS w_no_r4
        FROM read_csv_auto('data/raw/edge.csv', header=true) e
        INNER JOIN labeled_uids_tbl l1 ON e.src = l1.user_id
        INNER JOIN labeled_uids_tbl l2 ON e.dst = l2.user_id
        """
    ).fetchdf()
    logger.info(
        f"Loaded {len(edges_full):,} labeled-subgraph edges "
        f"({int((edges_full['w_no_r4'] > 0).sum()):,} survive without r4)"
    )

    def _louvain_features(edges_sub: pd.DataFrame, weight_col: str, prefix: str) -> pd.DataFrame:
        sub = edges_sub[edges_sub[weight_col] > 0]
        G = nx.from_pandas_edgelist(sub, source="src", target="dst", edge_attr=weight_col)
        part = community_louvain.best_partition(G, weight=weight_col, random_state=settings.split.random_state)
        comm_sizes: Dict[int, int] = {}
        for c in part.values():
            comm_sizes[c] = comm_sizes.get(c, 0) + 1

        rows = []
        for uid in labeled_uids["user_id"].values:
            uid_int = int(uid)
            cid = part.get(uid_int, -uid_int - 1)  # singleton isolated community ID
            rows.append(
                {
                    "user_id": uid_int,
                    f"{prefix}_comm_id": cid,
                    f"{prefix}_comm_size": comm_sizes.get(cid, 1),
                    f"{prefix}_sub_degree": G.degree(uid_int) if uid_int in G else 0,
                }
            )
        return pd.DataFrame(rows)

    full_sub_feats = _louvain_features(edges_full, "w_full", "sub_full")
    no_r4_sub_feats = _louvain_features(edges_full, "w_no_r4", "sub_no_r4")

    # Compute train-only Louvain purity for Full vs No-r4
    train_labels = dict(zip(train_df["user_id"].astype(int), train_df["label"].astype(int)))

    def _purity(comm_df: pd.DataFrame, col: str) -> Dict[str, Any]:
        counts: Dict[int, List[int]] = {}
        covered = 0
        for _, r in comm_df.iterrows():
            uid = int(r["user_id"])
            if uid in train_labels:
                cid = int(r[col])
                if cid >= 0:
                    covered += 1
                    lbl = train_labels[uid]
                    counts.setdefault(cid, [0, 0])[lbl] += 1
        pure = sum(max(v) for v in counts.values())
        return {
            "train_covered_nodes": covered,
            "train_coverage_pct": round(covered / max(1, len(train_labels)), 4),
            "louvain_purity": round(pure / max(1, covered), 4),
        }

    purity_full = _purity(full_sub_feats, "sub_full_comm_id")
    purity_no_r4 = _purity(no_r4_sub_feats, "sub_no_r4_comm_id")

    behavior_cols = [
        "transaction_count", "unique_skus", "active_days", "transactions_per_active_day",
        "r1_transaction_count", "r1_unique_values", "r3_transaction_count", "r3_unique_values",
        "r6_transaction_count", "r6_unique_values", "r7_transaction_count", "r7_unique_values",
        "r8_transaction_count", "r8_unique_values",
    ]

    def _enrich(df: pd.DataFrame) -> pd.DataFrame:
        out = df.merge(deg_df, on="user_id", how="left", suffixes=("", "_u"))
        out = out.merge(full_sub_feats, on="user_id", how="left")
        out = out.merge(no_r4_sub_feats, on="user_id", how="left")
        return out

    tr_e = _enrich(train_df)
    va_e = _enrich(val_df)
    te_e = _enrich(test_df)

    y_tr = tr_e["label"].astype(int).values
    y_va = va_e["label"].astype(int).values
    y_te = te_e["label"].astype(int).values
    class_ratio = float((y_tr == 0).sum() / (y_tr == 1).sum())

    variants = {
        "Full Graph (Global Louvain + r4)": (
            behavior_cols + ["degree", "r1_deg", "r2_deg", "r3_deg", "r4_deg", "r5_deg", "r6_deg", "r7_deg", "r8_deg", "community_size"],
            "community_id",
        ),
        "Labeled Subgraph (With r4)": (
            behavior_cols + ["degree", "r1_deg", "r2_deg", "r3_deg", "r4_deg", "r5_deg", "r6_deg", "r7_deg", "r8_deg", "sub_full_comm_size", "sub_full_sub_degree"],
            "sub_full_comm_id",
        ),
        "No-r4 Graph (Retail Store Removed)": (
            behavior_cols + ["degree_no_r4", "r1_deg", "r2_deg", "r3_deg", "r5_deg", "r6_deg", "r7_deg", "r8_deg", "sub_no_r4_comm_size", "sub_no_r4_sub_degree"],
            "sub_no_r4_comm_id",
        ),
        "No-r4 Graph (Behavior + Degrees Only, No Community Prior)": (
            behavior_cols + ["degree_no_r4", "r1_deg", "r2_deg", "r3_deg", "r5_deg", "r6_deg", "r7_deg", "r8_deg", "sub_no_r4_sub_degree"],
            None,
        ),
    }

    ablation_rows = []
    small_group_metrics = {}

    for name, (feat_cols, comm_col) in variants.items():
        X_tr = tr_e[feat_cols].copy()
        X_va = va_e[feat_cols].copy()
        X_te = te_e[feat_cols].copy()

        if comm_col is not None:
            enc = OutOfFoldCommunityEncoder(
                group_col=comm_col,
                target_col="label",
                strategy="k_fold",
                n_splits=settings.leakage.num_folds,
                alpha=settings.leakage.smoothing_prior_alpha,
                random_state=settings.split.random_state,
            )
            X_tr["comm_oof"] = enc.fit_transform_train(tr_e).values
            X_va["comm_oof"] = enc.transform_eval(va_e).values
            X_te["comm_oof"] = enc.transform_eval(te_e).values

        model = XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=class_ratio,
            eval_metric="logloss",
            n_jobs=-1,
            random_state=settings.split.random_state,
        )
        model.fit(X_tr.fillna(0), y_tr)
        val_probs = model.predict_proba(X_va.fillna(0))[:, 1]
        test_probs = model.predict_proba(X_te.fillna(0))[:, 1]

        res = {
            "variant": name,
            "val_pr_auc": round(float(average_precision_score(y_va, val_probs)), 4),
            **_evaluate_binary_predictions(y_te, test_probs, threshold=0.50),
        }
        ablation_rows.append(res)
        logger.info(
            f"  {name:55s} | Test PR-AUC={res['pr_auc']:.4f} | ROC-AUC={res['roc_auc']:.4f} | "
            f"F1={res['f1']:.4f} | P@100={res['precision_at_100']:.2%}"
        )

        # Small-group (<10 vs >=10) recall breakdown on the test split
        if name in ("Full Graph (Global Louvain + r4)", "No-r4 Graph (Retail Store Removed)"):
            small_mask = te_e["community_size"].values < 10
            large_mask = ~small_mask
            small_group_metrics[name] = {
                "small_lt_10": {
                    "count": int(small_mask.sum()),
                    "fraud_count": int(y_te[small_mask].sum()),
                    **_evaluate_binary_predictions(y_te[small_mask], test_probs[small_mask], threshold=0.50),
                },
                "large_ge_10": {
                    "count": int(large_mask.sum()),
                    "fraud_count": int(y_te[large_mask].sum()),
                    **_evaluate_binary_predictions(y_te[large_mask], test_probs[large_mask], threshold=0.50),
                },
            }

    return {
        "purity_comparison": {"full_subgraph": purity_full, "no_r4_subgraph": purity_no_r4},
        "r4_ablation": ablation_rows,
        "small_group_recall": small_group_metrics,
        "elapsed_seconds": round(time.time() - t0, 2),
    }


def run_weighting_and_cap_ablation(
    train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame
) -> Dict[str, Any]:
    """Compares IDF weighting vs PromoGuardian w_ij weighting and group-size cap sensitivity."""
    logger.info("=== 2. RELATION WEIGHTING & GROUP-SIZE CAP SENSITIVITY ===")
    t0 = time.time()

    con = duckdb.connect()
    con.execute(f"SET memory_limit='{settings.duckdb_memory_limit}'")

    all_labeled = pd.concat([train_df, val_df, test_df], ignore_index=True)
    con.register("labeled_uids_tbl", all_labeled[["user_id"]].drop_duplicates())

    # A. Edge.csv Weighting Ablation: Unweighted vs Raw r_score sum vs PromoGuardian sigmoid-weighted proxy
    # On edge.csv, each row already stores r1_score..r8_score (PromoGuardian same-day co-occurrence weights).
    # Compare: (1) unweighted degree, (2) PromoGuardian edge-score weighted degree, (3) IDF-normalized degree
    edge_deg_df = con.execute(
        """
        WITH incident AS (
            SELECT src AS user_id,
                   1.0 AS cnt,
                   (r1_score + r2_score + r3_score + r4_score + r5_score + r6_score + r7_score + r8_score) AS pg_w,
                   (CASE WHEN r1_score>0 THEN 1 ELSE 0 END + CASE WHEN r2_score>0 THEN 1 ELSE 0 END +
                    CASE WHEN r3_score>0 THEN 1 ELSE 0 END + CASE WHEN r4_score>0 THEN 1 ELSE 0 END +
                    CASE WHEN r5_score>0 THEN 1 ELSE 0 END + CASE WHEN r6_score>0 THEN 1 ELSE 0 END +
                    CASE WHEN r7_score>0 THEN 1 ELSE 0 END + CASE WHEN r8_score>0 THEN 1 ELSE 0 END) AS rel_cnt
            FROM read_csv_auto('data/raw/edge.csv', header=true)
            WHERE src IN (SELECT user_id FROM labeled_uids_tbl)
            UNION ALL
            SELECT dst AS user_id,
                   1.0 AS cnt,
                   (r1_score + r2_score + r3_score + r4_score + r5_score + r6_score + r7_score + r8_score) AS pg_w,
                   (CASE WHEN r1_score>0 THEN 1 ELSE 0 END + CASE WHEN r2_score>0 THEN 1 ELSE 0 END +
                    CASE WHEN r3_score>0 THEN 1 ELSE 0 END + CASE WHEN r4_score>0 THEN 1 ELSE 0 END +
                    CASE WHEN r5_score>0 THEN 1 ELSE 0 END + CASE WHEN r6_score>0 THEN 1 ELSE 0 END +
                    CASE WHEN r7_score>0 THEN 1 ELSE 0 END + CASE WHEN r8_score>0 THEN 1 ELSE 0 END) AS rel_cnt
            FROM read_csv_auto('data/raw/edge.csv', header=true)
            WHERE dst IN (SELECT user_id FROM labeled_uids_tbl)
        )
        SELECT
            user_id,
            SUM(cnt) AS unweighted_deg,
            SUM(pg_w) AS pg_weighted_deg,
            SUM(pg_w * rel_cnt) AS fused_multi_rel_deg
        FROM incident
        GROUP BY user_id
        """
    ).fetchdf()

    # B. Context-scoped graph (order_train.csv) group_size cap & weighting sensitivity
    # Measure edge yield & labeled-pair homophily across group_size caps (10, 25, 50)
    # and compare IDF weighting vs PromoGuardian's w_ij = freq(i,j)/max(freq(i),freq(j)) * sigmoid(max)
    train_labels_df = train_df[["user_id", "label"]].copy()
    con.register("train_labels_tbl", train_labels_df)

    cap_results = []
    for cap in (10, 25, 50):
        q = f"""
        WITH scoped_groups AS (
            SELECT
                order_time,
                sku_id,
                r7 AS rel_val,
                COUNT(DISTINCT id) AS grp_size
            FROM read_csv_auto('data/raw/order_train.csv', header=true)
            WHERE r7 IS NOT NULL
            GROUP BY order_time, sku_id, r7
            HAVING COUNT(DISTINCT id) BETWEEN 2 AND {cap}
        ),
        members AS (
            SELECT DISTINCT o.order_time, o.sku_id, o.r7 AS rel_val, o.id AS user_id, s.grp_size
            FROM read_csv_auto('data/raw/order_train.csv', header=true) o
            INNER JOIN scoped_groups s
              ON o.order_time = s.order_time AND o.sku_id = s.sku_id AND o.r7 = s.rel_val
        ),
        user_freq AS (
            SELECT user_id, COUNT(*) AS u_freq FROM members GROUP BY user_id
        ),
        pairs AS (
            SELECT
                a.user_id AS src,
                b.user_id AS dst,
                COUNT(*) AS co_occ,
                AVG(1.0 / LOG2(a.grp_size + 1.0)) AS idf_weight,
                COUNT(*)::DOUBLE / GREATEST(MAX(fa.u_freq), MAX(fb.u_freq)) *
                    (1.0 / (1.0 + EXP(-GREATEST(MAX(fa.u_freq), MAX(fb.u_freq))))) AS pg_weight
            FROM members a
            INNER JOIN members b
              ON a.order_time = b.order_time AND a.sku_id = b.sku_id AND a.rel_val = b.rel_val AND a.user_id < b.user_id
            INNER JOIN user_freq fa ON a.user_id = fa.user_id
            INNER JOIN user_freq fb ON b.user_id = fb.user_id
            GROUP BY a.user_id, b.user_id
        ),
        labeled_pairs AS (
            SELECT p.*, t1.label AS l1, t2.label AS l2
            FROM pairs p
            INNER JOIN train_labels_tbl t1 ON p.src = t1.user_id
            INNER JOIN train_labels_tbl t2 ON p.dst = t2.user_id
        )
        SELECT
            (SELECT COUNT(*) FROM pairs) AS total_r7_edges,
            COUNT(*) AS train_labeled_edges,
            ROUND(AVG(idf_weight), 4) AS mean_idf_weight,
            ROUND(AVG(pg_weight), 4) AS mean_pg_weight,
            ROUND(AVG(CASE WHEN l1 = 1 AND l2 = 1 THEN 1.0 ELSE 0.0 END), 4) AS both_fraud_rate,
            ROUND(AVG(CASE WHEN l1 = l2 THEN 1.0 ELSE 0.0 END), 4) AS label_agreement
        FROM labeled_pairs
        """
        df_cap = con.execute(q).fetchdf()
        row = df_cap.iloc[0].to_dict()
        row["group_size_cap"] = cap
        cap_results.append(row)
        logger.info(
            f"  r7 Context Cap <= {cap:2d} | Edges={int(row['total_r7_edges']):,} | "
            f"Labeled={int(row['train_labeled_edges']):,} | Agreement={row['label_agreement']:.4f} | "
            f"Mean IDF={row['mean_idf_weight']:.4f} vs PG w_ij={row['mean_pg_weight']:.4f}"
        )

    # Compare edge.csv weighting modes in XGBoost
    def _attach(df: pd.DataFrame) -> pd.DataFrame:
        return df.merge(edge_deg_df, on="user_id", how="left").fillna(0)

    tr_w = _attach(train_df)
    va_w = _attach(val_df)
    te_w = _attach(test_df)
    y_tr = tr_w["label"].astype(int).values
    y_te = te_w["label"].astype(int).values
    class_ratio = float((y_tr == 0).sum() / (y_tr == 1).sum())

    behavior_cols = [
        "transaction_count", "unique_skus", "active_days", "transactions_per_active_day",
        "r1_transaction_count", "r1_unique_values", "r3_transaction_count", "r3_unique_values",
        "r6_transaction_count", "r6_unique_values", "r7_transaction_count", "r7_unique_values",
        "r8_transaction_count", "r8_unique_values",
    ]

    weight_ablation = []
    for label, w_col in [
        ("Unweighted Edge Count (edge.csv)", ["unweighted_deg"]),
        ("PromoGuardian Score-Weighted (edge.csv)", ["pg_weighted_deg"]),
        ("Fused Multi-Relation Score-Weighted", ["pg_weighted_deg", "fused_multi_rel_deg"]),
        ("Combined (Unweighted + PG Weighted + Fused)", ["unweighted_deg", "pg_weighted_deg", "fused_multi_rel_deg"]),
    ]:
        cols = behavior_cols + w_col
        xgb = XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.05,
            scale_pos_weight=class_ratio, eval_metric="logloss",
            n_jobs=-1, random_state=settings.split.random_state,
        )
        xgb.fit(tr_w[cols], y_tr)
        probs = xgb.predict_proba(te_w[cols])[:, 1]
        res = {"weighting_mode": label, **_evaluate_binary_predictions(y_te, probs)}
        weight_ablation.append(res)
        logger.info(f"  {label:44s} | Test PR-AUC={res['pr_auc']:.4f} | ROC-AUC={res['roc_auc']:.4f}")

    return {
        "context_cap_and_weight_sensitivity": cap_results,
        "edge_weighting_ablation": weight_ablation,
        "elapsed_seconds": round(time.time() - t0, 2),
    }


def main():
    set_seed(settings.split.random_state)
    train_df, val_df, test_df = load_and_split_data()

    r4_results = run_no_r4_label_bias_ablation(train_df, val_df, test_df)
    weight_results = run_weighting_and_cap_ablation(train_df, val_df, test_df)

    out = {
        "label_bias_and_small_groups": r4_results,
        "weighting_and_cap_sensitivity": weight_results,
    }
    os.makedirs("reports", exist_ok=True)
    out_path = Path("reports/label_bias_and_graph_ablations.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    logger.info(f"Saved results to {out_path}")


if __name__ == "__main__":
    main()
