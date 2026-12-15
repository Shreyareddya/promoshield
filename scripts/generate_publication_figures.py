"""Phase 18: Generate High-Resolution Publication Figures for IEEE Paper & Defense Deck.

Generates 300 DPI publication-ready figures directly from frozen test predictions,
saved stacking/explainer bundles, and real Louvain collusion subgraphs:
1. reports/figures/promoshield_pr_roc_calibration.png
2. reports/figures/promoshield_treeshap_waterfall.png
3. reports/figures/promoshield_collusion_ring.png
"""

import os
from pathlib import Path
import duckdb
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx
import numpy as np
import pandas as pd
import shap
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from xgboost import XGBClassifier

from src.config import settings
from src.models.baselines import load_and_split_data, prepare_feature_configurations
from src.models.stacking_ensemble import build_ensemble_features
from src.utils.seed import set_seed

OUT_DIR = Path("reports/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def generate_pr_roc_calibration_figure():
    """Creates 3-panel PR curve, ROC curve, and Isotonic Calibration reliability plot."""
    set_seed(settings.split.random_state)
    train_df, val_df, test_df = load_and_split_data()
    configs = prepare_feature_configurations(train_df, val_df, test_df)

    y_tr_beh = train_df["label"].astype(int).values
    y_te_beh = test_df["label"].astype(int).values
    class_ratio = float((y_tr_beh == 0).sum() / (y_tr_beh == 1).sum())

    # 1. Behavioral Only XGBoost
    xgb_beh = XGBClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, scale_pos_weight=class_ratio, eval_metric="logloss",
        n_jobs=-1, random_state=settings.split.random_state,
    )
    xgb_beh.fit(configs["Behavioral Only"]["train"], y_tr_beh)
    p_beh = xgb_beh.predict_proba(configs["Behavioral Only"]["test"])[:, 1]

    # 2. Combined PromoShield OOF XGBoost (22 feats)
    xgb_comb = XGBClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, scale_pos_weight=class_ratio, eval_metric="logloss",
        n_jobs=-1, random_state=settings.split.random_state,
    )
    xgb_comb.fit(configs["Combined PromoShield (OOF Leak-Free)"]["train"], y_tr_beh)
    p_comb = xgb_comb.predict_proba(configs["Combined PromoShield (OOF Leak-Free)"]["test"])[:, 1]

    # 3. Stacking Ensemble + GNN (55 feats) and Calibrated Model
    _, _, X_test, _, _, y_test, _ = build_ensemble_features()
    stacking_bundle = joblib.load("data/processed/promoshield_stacking_ensemble.joblib")
    base_models = stacking_bundle["base_models"]
    meta_learner = stacking_bundle["meta_learner"]
    test_meta_X = np.column_stack([
        m.predict_proba(X_test)[:, 1] for m in base_models.values()
    ])
    p_stack = meta_learner.predict_proba(test_meta_X)[:, 1]

    explainer_bundle = joblib.load("data/processed/promoshield_explainer.joblib")
    p_uncal = explainer_bundle["base_model"].predict_proba(X_test.values)[:, 1]
    p_cal = explainer_bundle["model"].predict_proba(X_test.values)[:, 1]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    # Panel A: Precision-Recall Curves
    ax = axes[0]
    curves = [
        ("Behavioral Only (XGB)", p_beh, "#94a3b8", "--"),
        ("Combined OOF (XGB, 22f)", p_comb, "#3b82f6", "-."),
        ("Stacking + GNN (55f)", p_stack, "#059669", "-"),
    ]
    for label, probs, color, ls in curves:
        prec, rec, _ = precision_recall_curve(y_test, probs)
        ap = average_precision_score(y_test, probs)
        ax.plot(rec, prec, color=color, linestyle=ls, linewidth=2.0, label=f"{label} (AP={ap:.4f})")

    prevalence = float(np.mean(y_test))
    ax.axhline(prevalence, color="#ef4444", linestyle=":", linewidth=1.3, label=f"Chance ({prevalence:.4f})")
    ax.set_title("(a) Precision-Recall Curves (Test Set)")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left", frameon=True)

    # Panel B: ROC Curves
    ax = axes[1]
    for label, probs, color, ls in curves:
        fpr, tpr, _ = roc_curve(y_test, probs)
        auc_v = roc_auc_score(y_test, probs)
        ax.plot(fpr, tpr, color=color, linestyle=ls, linewidth=2.0, label=f"{label} (AUC={auc_v:.4f})")
    ax.plot([0, 1], [0, 1], color="#ef4444", linestyle=":", linewidth=1.3, label="Random (AUC=0.5000)")
    ax.set_title("(b) ROC Curves (Test Set)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", frameon=True)

    # Panel C: Calibration Reliability Curve
    ax = axes[2]
    frac_uncal, mean_uncal = calibration_curve(y_test, p_uncal, n_bins=10, strategy="quantile")
    frac_cal, mean_cal = calibration_curve(y_test, p_cal, n_bins=10, strategy="quantile")
    brier_uncal = brier_score_loss(y_test, p_uncal)
    brier_cal = brier_score_loss(y_test, p_cal)

    ax.plot([0, 1], [0, 1], "k:", linewidth=1.2, label="Perfect Calibration")
    ax.plot(mean_uncal, frac_uncal, "s--", color="#f59e0b", linewidth=1.8, markersize=5,
            label=f"Uncalibrated XGB (Brier={brier_uncal:.4f})")
    ax.plot(mean_cal, frac_cal, "o-", color="#059669", linewidth=2.1, markersize=5,
            label=f"Isotonic Calibrated (Brier={brier_cal:.4f})")
    ax.axvline(0.0909, color="#6366f1", linestyle="--", linewidth=1.3, label="Cost Threshold p* = 0.0909")
    ax.set_title("(c) Probability Calibration Reliability")
    ax.set_xlabel("Mean Predicted Fraud Probability")
    ax.set_ylabel("Empirical Fraud Fraction")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", frameon=True)

    plt.tight_layout()
    out_path = OUT_DIR / "promoshield_pr_roc_calibration.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def generate_treeshap_figure():
    """Creates 2-panel Global TreeSHAP Importance + Local Waterfall Attribution figure."""
    set_seed(settings.split.random_state)
    _, _, test_df = load_and_split_data()
    _, _, X_test, _, _, y_test, feature_names = build_ensemble_features()
    explainer_bundle = joblib.load("data/processed/promoshield_explainer.joblib")

    global_imp = pd.DataFrame(explainer_bundle["global_importance"]).head(12).iloc[::-1]

    # Pick a representative high-risk test fraud user for local waterfall
    cal_probs = explainer_bundle["model"].predict_proba(X_test.values)[:, 1]
    fraud_indices = np.where((y_test == 1) & (cal_probs >= 0.70))[0]
    sample_idx = int(fraud_indices[0]) if len(fraud_indices) > 0 else int(np.argmax(cal_probs))
    uid = int(test_df.iloc[sample_idx]["user_id"])
    cal_score = float(cal_probs[sample_idx])

    tree_exp = shap.TreeExplainer(explainer_bundle["base_model"])
    shap_vec = tree_exp.shap_values(X_test.iloc[[sample_idx]].values)
    if isinstance(shap_vec, list):
        shap_vec = np.asarray(shap_vec[1][0], dtype=np.float64)
    else:
        shap_vec = np.asarray(shap_vec[0], dtype=np.float64)

    row_vals = X_test.iloc[sample_idx].values
    top_idx = np.argsort(np.abs(shap_vec))[::-1][:10][::-1]

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))

    # Panel A: Global Mean |SHAP|
    ax = axes[0]
    colors_g = ["#059669" if "community" in f or "degree" in f or "gnn" in f else "#64748b" for f in global_imp["feature"]]
    ax.barh(global_imp["feature"], global_imp["mean_abs_shap"], color=colors_g, edgecolor="none", height=0.68)
    for y_i, val in enumerate(global_imp["mean_abs_shap"]):
        ax.text(val + 0.015, y_i, f"{val:.3f}", va="center", fontsize=8.5, color="#1e293b")
    ax.set_title("(a) Global TreeSHAP Importance (Top 12 Features)")
    ax.set_xlabel("Mean |SHAP Value| (Log-Odds Contribution)")
    ax.set_xlim(0, global_imp["mean_abs_shap"].max() * 1.18)
    ax.grid(axis="x", alpha=0.25)

    # Panel B: Local Attribution Waterfall-Style Breakdown
    ax = axes[1]
    feats_l = [f"{feature_names[i]} = {row_vals[i]:.3f}" for i in top_idx]
    vals_l = [float(shap_vec[i]) for i in top_idx]
    colors_l = ["#e11d48" if v >= 0 else "#2563eb" for v in vals_l]
    ax.barh(feats_l, vals_l, color=colors_l, height=0.65)
    ax.axvline(0.0, color="#0f172a", linewidth=1.0)
    for y_i, v in enumerate(vals_l):
        offset = 0.03 if v >= 0 else -0.03
        ha = "left" if v >= 0 else "right"
        ax.text(v + offset, y_i, f"{v:+.3f}", va="center", ha=ha, fontsize=8.5, color="#1e293b")
    ax.set_title(f"(b) Local TreeSHAP Attribution — Test User #{uid} (Calibrated p={cal_score:.3f})")
    ax.set_xlabel("Local SHAP Value (Red = Increases Risk, Blue = Decreases Risk)")
    span = max(abs(min(vals_l)), abs(max(vals_l)), 0.5)
    ax.set_xlim(-span * 1.28, span * 1.28)
    ax.grid(axis="x", alpha=0.25)

    plt.tight_layout()
    out_path = OUT_DIR / "promoshield_treeshap_waterfall.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def generate_collusion_ring_figure():
    """Renders a real multi-relational Louvain collusion ring from user_stats & edge.csv."""
    con = duckdb.connect()
    cand_df = con.execute("""
        SELECT u.group_id, COUNT(*) AS sample_nodes, AVG(u.group_fraud_ratio) AS fraud_ratio,
               MAX(u.group_size) AS group_size, SUM(CASE WHEN u.label = 1 THEN 1 ELSE 0 END) AS fraud_nodes
        FROM read_parquet('promo_dashboard/data/user_stats.parquet') u
        WHERE u.group_size BETWEEN 14 AND 26
          AND u.group_fraud_ratio >= 0.75
        GROUP BY u.group_id
        HAVING COUNT(*) >= 12
        ORDER BY fraud_nodes DESC, sample_nodes DESC
        LIMIT 8
    """).fetchdf()

    chosen_comm = int(cand_df["group_id"].iloc[0])
    nodes_df = con.execute("""
        SELECT id, label, degree, group_fraud_ratio, r2_deg, r4_deg, r6_deg, r7_deg
        FROM read_parquet('promo_dashboard/data/user_stats.parquet')
        WHERE group_id = ?
        ORDER BY degree DESC
        LIMIT 26
    """, [chosen_comm]).fetchdf()

    uids = ",".join(str(int(x)) for x in nodes_df["id"].tolist())
    edges_df = con.execute(f"""
        SELECT src, dst, r1_score, r2_score, r3_score, r4_score, r5_score, r6_score, r7_score, r8_score
        FROM read_csv_auto('data/raw/edge.csv')
        WHERE src IN ({uids}) AND dst IN ({uids})
    """).fetchdf()

    G = nx.Graph()
    for _, r in nodes_df.iterrows():
        lbl = int(r["label"]) if pd.notna(r["label"]) else -1
        G.add_node(
            int(r["id"]),
            label=lbl,
            degree=int(r["degree"]),
        )
    for _, e in edges_df.iterrows():
        r_priv = float(e.get("r2_score", 0.0) or 0.0) + float(e.get("r4_score", 0.0) or 0.0)
        r_pub = sum(float(e.get(f"r{k}_score", 0.0) or 0.0) for k in (1, 3, 5, 6, 7, 8))
        w = r_priv + r_pub
        dom = "private" if r_priv > 0 else "promo"
        G.add_edge(int(e["src"]), int(e["dst"]), weight=max(0.8, w), dom=dom)

    fig, ax = plt.subplots(figsize=(9.5, 6.5))
    pos = nx.spring_layout(G, seed=42, k=0.75)

    node_colors = []
    node_sizes = []
    for n in G.nodes():
        lbl = G.nodes[n]["label"]
        deg = G.nodes[n]["degree"]
        if lbl == 1:
            node_colors.append("#e11d48")
        elif lbl == 0:
            node_colors.append("#2563eb")
        else:
            node_colors.append("#f59e0b")
        node_sizes.append(min(720, 160 + deg * 16))

    priv_edges = [(u, v) for u, v, d in G.edges(data=True) if d["dom"] == "private"]
    pub_edges = [(u, v) for u, v, d in G.edges(data=True) if d["dom"] != "private"]
    if pub_edges:
        nx.draw_networkx_edges(G, pos, edgelist=pub_edges, ax=ax, width=1.2, alpha=0.45, edge_color="#64748b")
    if priv_edges:
        nx.draw_networkx_edges(G, pos, edgelist=priv_edges, ax=ax, width=2.1, alpha=0.75, edge_color="#9333ea")

    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=node_colors, node_size=node_sizes, edgecolors="#0f172a", linewidths=1.1)

    top_hubs = sorted(G.nodes(), key=lambda x: G.nodes[x]["degree"], reverse=True)[:6]
    labels = {n: f"#{n} (d={G.nodes[n]['degree']})" for n in top_hubs}
    nx.draw_networkx_labels(G, pos, labels=labels, ax=ax, font_size=7.5, font_weight="bold",
                            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75))

    legend_handles = [
        mpatches.Patch(color="#e11d48", label="Confirmed Abuser (label=1)"),
        mpatches.Patch(color="#f59e0b", label="Unlabeled Suspect (label=-1)"),
        mpatches.Patch(color="#2563eb", label="Normal Account (label=0)"),
        mpatches.Patch(color="#9333ea", label="Private Anchor Edge (r2/r4)"),
        mpatches.Patch(color="#64748b", label="Shared Promo/Delivery Edge"),
    ]
    ax.legend(handles=legend_handles, loc="upper right", frameon=True, fontsize=8.5)
    fraud_ratio = float(nodes_df["group_fraud_ratio"].iloc[0])
    ax.set_title(
        f"Real Multi-Relational Collusion Ring — Louvain Community #{chosen_comm}\n"
        f"({G.number_of_nodes()} Nodes, {G.number_of_edges()} Edges, Train Fraud Ratio = {fraud_ratio:.1%})"
    )
    ax.axis("off")

    out_path = OUT_DIR / "promoshield_collusion_ring.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    import sys
    if "--ring-only" in sys.argv:
        generate_collusion_ring_figure()
    else:
        generate_pr_roc_calibration_figure()
        generate_treeshap_figure()
        generate_collusion_ring_figure()
