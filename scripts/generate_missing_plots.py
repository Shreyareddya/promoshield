"""Generate missing IEEE publication figures: Cost-Sensitivity Curve and PSI/ADWIN Drift Plot."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "figure.dpi": 300,
    }
)


def plot_cost_sensitivity():
    with open("reports/like_for_like_and_rigor.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    rows = data["cost_sensitivity"]

    ratios = [r["cost_ratio_fn_fp"] for r in rows]
    thresholds = [r["optimal_threshold"] for r in rows]
    precision = [r["precision"] * 100 for r in rows]
    recall = [r["recall"] * 100 for r in rows]
    f1 = [r["f1"] * 100 for r in rows]
    flagged = [r["flagged_pct"] for r in rows]
    savings_k = [r["net_savings_usd"] / 1000.0 for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    x = np.arange(len(ratios))

    ax1.plot(x, recall, marker="o", linewidth=2.2, color="#0d9488", label="Recall (%)")
    ax1.plot(x, precision, marker="s", linewidth=2.2, color="#2563eb", label="Precision (%)")
    ax1.plot(x, f1, marker="^", linewidth=2.0, linestyle="--", color="#7c3aed", label="F1-Score (%)")
    ax1.plot(x, flagged, marker="d", linewidth=1.8, linestyle=":", color="#d97706", label="Flagged Queue (%)")
    ax1.axvline(2, color="#64748b", linestyle="-.", alpha=0.6, label="Default 10:1 (p*=0.0909)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{r}\n(p*={t:.3f})" for r, t in zip(ratios, thresholds)], fontsize=8.5)
    ax1.set_xlabel("Assumed Fraud-to-Audit Cost Ratio ($C_{FN}:C_{FP}$, $C_{FP}=\\$10$)")
    ax1.set_ylabel("Percentage (%)")
    ax1.set_ylim(0, 105)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="lower left", fontsize=8)
    ax1.set_title("(a) Operating Trade-Off Across Cost Ratios")

    bars = ax2.bar(x, savings_k, color=["#94a3b8", "#38bdf8", "#0d9488", "#059669", "#047857"], width=0.56)
    for bar, val in zip(bars, savings_k):
        ax2.text(bar.get_x() + bar.get_width() / 2.0, val + 6, f"${val:.1f}k", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(ratios, fontsize=9)
    ax2.set_xlabel("Assumed Fraud-to-Audit Cost Ratio ($C_{FN}:C_{FP}$)")
    ax2.set_ylabel("Simulated Net Savings ($ Thousands USD)")
    ax2.set_ylim(0, max(savings_k) * 1.18)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax2.set_title("(b) Simulated Net Savings on Test Partition (N=9,477)")

    plt.tight_layout()
    out = Path("reports/figures/promoshield_cost_sensitivity.png")
    fig.savefig(out, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved {out}")


def plot_drift_monitoring():
    with open("reports/drift_monitoring_snapshot.json", "r", encoding="utf-8") as f:
        snap = json.load(f)

    feats = sorted(snap["feature_drift"], key=lambda r: r["psi_score"], reverse=True)[:12]
    names = [r["feature_name"] for r in feats][::-1]
    psis = [r["psi_score"] for r in feats][::-1]
    kss = [r["ks_statistic"] for r in feats][::-1]
    colors = ["#dc2626" if p >= 0.25 else ("#d97706" if p >= 0.10 else "#0d9488") for p in psis]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6))
    y = np.arange(len(names))

    ax1.barh(y, psis, color=colors, height=0.62, alpha=0.9)
    ax1.axvline(0.10, color="#d97706", linestyle="--", linewidth=1.4, label="Moderate PSI (0.10)")
    ax1.axvline(0.25, color="#dc2626", linestyle="--", linewidth=1.4, label="Severe PSI (0.25)")
    for yi, p, ks in zip(y, psis, kss):
        ax1.text(p + 0.01, yi, f"PSI={p:.3f} (KS={ks:.2f})", va="center", fontsize=8)
    ax1.set_yticks(y)
    ax1.set_yticklabels(names, fontsize=8.5)
    ax1.set_xlim(0, max(max(psis) * 1.52, 0.78))
    ax1.set_xlabel("Population Stability Index (PSI)")
    ax1.set_title("(a) Top Feature Covariate Drift (Labeled Ref vs. Unlabeled Batch)")
    ax1.legend(loc="lower right", fontsize=8)
    ax1.grid(True, axis="x", linestyle="--", alpha=0.35)

    alerts = snap.get("adwin_alerts", [])
    if alerts:
        a_names = [a["stream"] for a in alerts]
        base_means = [a["baseline_mean"] for a in alerts]
        curr_means = [a["current_mean"] for a in alerts]
        xa = np.arange(len(a_names))
        w = 0.36
        ax2.bar(xa - w / 2, base_means, width=w, color="#2563eb", label="Baseline Mean (May 13-20)")
        ax2.bar(xa + w / 2, curr_means, width=w, color="#f97316", label="Unlabeled Mean (May 20-28)")
        ax2.set_xticks(xa)
        ax2.set_xticklabels(a_names, rotation=20, ha="right", fontsize=8.5)
        ax2.set_ylabel("Mean Value (Log Scale)")
        ax2.set_yscale("log")
        ax2.set_ylim(1.5, 22)
        ax2.set_title(f"(b) River ADWIN Alerts (Score PSI = {snap['score_psi']:.4f})")
        ax2.legend(loc="upper left", fontsize=8)
        ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
    else:
        ax2.text(0.5, 0.5, f"No ADWIN Alerts\nScore PSI = {snap['score_psi']:.4f}", ha="center", va="center")
        ax2.set_title("(b) River ADWIN Stream Summary")

    plt.tight_layout()
    out = Path("reports/figures/promoshield_drift_monitoring.png")
    fig.savefig(out, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    plot_cost_sensitivity()
    plot_drift_monitoring()
