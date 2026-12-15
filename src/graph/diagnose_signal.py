"""Step 3: Diagnose the weak signal before changing anything.
Computes:
1. Per-feature AUC (ROC-AUC and PR-AUC) on train only.
2. Fraud rate by feature quantile bucket on train only.
3. Selection effects: Labeled 63k vs Full 3.27M nodes.
4. Label homophily and assortativity by relation on train labels only.
"""

import os
import duckdb
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

from src.config import settings
from src.models.baselines import load_and_split_data

def run_signal_diagnosis():
    print("=== STEP 3: DIAGNOSING SIGNAL AND RELATION HOMOPHILY ===")
    
    # 1. Load frozen split
    train_df, val_df, test_df = load_and_split_data()
    y_train = train_df["label"].astype(int).values
    baseline_pr_auc = y_train.mean()
    print(f"Train users: {len(train_df):,} | Fraud prevalence: {baseline_pr_auc:.4%}")

    # 2. Per-feature AUC on TRAIN ONLY
    print("\n--- 1. Per-Feature Predictive Power on Train Only ---")
    behavior_cols = [
        "transaction_count", "unique_skus", "active_days", "transactions_per_active_day",
        "r1_transaction_count", "r1_unique_values", "r3_transaction_count", "r3_unique_values",
        "r6_transaction_count", "r6_unique_values", "r7_transaction_count", "r7_unique_values",
        "r8_transaction_count", "r8_unique_values"
    ]
    graph_cols = [
        "degree", "weighted_degree", "r1_degree", "r3_degree", "r6_degree", "r7_degree", "r8_degree", "community_size"
    ]
    
    feature_metrics = []
    for col in behavior_cols + graph_cols:
        vals = train_df[col].fillna(0).values
        # Handle constant features
        if np.all(vals == vals[0]):
            roc = 0.5
            pr = baseline_pr_auc
        else:
            try:
                roc = roc_auc_score(y_train, vals)
                # If feature is negatively correlated, report AUC > 0.5 for ranking
                if roc < 0.5:
                    roc_effective = 1.0 - roc
                    pr = average_precision_score(y_train, -vals)
                else:
                    roc_effective = roc
                    pr = average_precision_score(y_train, vals)
            except Exception:
                roc = 0.5
                roc_effective = 0.5
                pr = baseline_pr_auc
                
        category = "Behavioral" if col in behavior_cols else "Graph"
        feature_metrics.append({
            "feature": col,
            "category": category,
            "roc_auc": round(roc, 4),
            "effective_roc_auc": round(roc_effective, 4),
            "pr_auc": round(pr, 4),
            "lift_over_chance": round(pr - baseline_pr_auc, 4)
        })

    df_feat_metrics = pd.DataFrame(feature_metrics).sort_values("effective_roc_auc", ascending=False)
    print(df_feat_metrics.to_string(index=False))

    # 3. Decile Bucket Fraud Rates for Top Features on Train Only
    print("\n--- 2. Fraud Rate by Decile Buckets (Train Only) ---")
    top_feats = ["r6_degree", "degree", "r7_degree", "r1_unique_values", "transaction_count"]
    bucket_analysis = {}
    for feat in top_feats:
        vals = train_df[feat].fillna(0)
        # 5 quantile bins to handle discrete ties
        try:
            bins = pd.qcut(vals, q=5, duplicates="drop")
            b_df = train_df.groupby(bins)["label"].agg(["count", "mean"]).reset_index()
            b_df.columns = ["bucket", "count", "fraud_rate"]
            bucket_analysis[feat] = b_df
            print(f"\nFeature: {feat}")
            print(b_df.to_string(index=False))
        except Exception as e:
            print(f"Error bucketing {feat}: {e}")

    # 4. Selection Effects: Labeled 63,179 vs Full 3.27M Nodes
    print("\n--- 3. Selection Effects: Labeled Subset vs Full Graph ---")
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{settings.duckdb_memory_limit}'")
    
    selection_query = """
    WITH full_pop AS (
        SELECT degree, r1_deg, r6_deg, r7_deg, r8_deg
        FROM read_parquet('promo_dashboard/data/user_stats.parquet')
    ),
    labeled_pop AS (
        SELECT degree, r1_deg, r6_deg, r7_deg, r8_deg
        FROM read_parquet('promo_dashboard/data/user_stats.parquet')
        WHERE id IN (SELECT CAST(user_id AS BIGINT) FROM read_parquet('data/features/promoshield_labeled_features.parquet'))
    )
    SELECT
        'Full 3.27M Users' AS population,
        COUNT(*) AS user_count,
        ROUND(AVG(degree), 2) AS mean_degree,
        ROUND(MEDIAN(degree), 2) AS median_degree,
        ROUND(AVG(r6_deg), 2) AS mean_r6_deg,
        ROUND(AVG(r7_deg), 2) AS mean_r7_deg
    FROM full_pop
    UNION ALL
    SELECT
        'Labeled 63,179 Users' AS population,
        COUNT(*) AS user_count,
        ROUND(AVG(degree), 2) AS mean_degree,
        ROUND(MEDIAN(degree), 2) AS median_degree,
        ROUND(AVG(r6_deg), 2) AS mean_r6_deg,
        ROUND(AVG(r7_deg), 2) AS mean_r7_deg
    FROM labeled_pop
    """
    df_selection = con.execute(selection_query).df()
    print(df_selection.to_string(index=False))

    # 5. Label Homophily / Assortativity by Relation (Train Labels Only!)
    print("\n--- 4. Label Homophily & Assortativity by Relation (Train Labels Only) ---")
    train_users_set = set(train_df["user_id"].astype(str))
    train_label_dict = dict(zip(train_df["user_id"].astype(str), train_df["label"].astype(int)))
    
    # Register train labels table in DuckDB
    con.register("train_labels_tbl", pd.DataFrame({
        "user_id": list(train_label_dict.keys()),
        "label": list(train_label_dict.values())
    }))

    edge_csv_path = "data/raw/edge.csv"
    homophily_results = []
    
    all_relations = ["r1", "r2", "r3", "r4", "r5", "r6", "r7", "r8"]
    
    for r in all_relations:
        h_query = f"""
        WITH labeled_edges AS (
            SELECT
                e.src,
                e.dst,
                t1.label AS l_src,
                t2.label AS l_dst
            FROM read_csv_auto('{edge_csv_path}', header=true) e
            INNER JOIN train_labels_tbl t1 ON CAST(e.src AS VARCHAR) = t1.user_id
            INNER JOIN train_labels_tbl t2 ON CAST(e.dst AS VARCHAR) = t2.user_id
            WHERE e.{r}_score > 0
        )
        SELECT
            '{r}' AS relation,
            COUNT(*) AS total_labeled_edges,
            COUNT(*) FILTER (WHERE l_src = 1 AND l_dst = 1) AS e_11,
            COUNT(*) FILTER (WHERE (l_src = 1 AND l_dst = 0) OR (l_src = 0 AND l_dst = 1)) AS e_10,
            COUNT(*) FILTER (WHERE l_src = 0 AND l_dst = 0) AS e_00
        FROM labeled_edges
        """
        df_h = con.execute(h_query).df()
        row = df_h.iloc[0]
        tot = row["total_labeled_edges"]
        e11 = row["e_11"]
        e10 = row["e_10"]
        e00 = row["e_00"]
        
        if tot > 0:
            # Fraction of edges touching fraud that connect to fraud: 2*e11 / (2*e11 + e10)
            h_fraud = (2 * e11) / (2 * e11 + e10) if (2 * e11 + e10) > 0 else 0.0
            # Expected under random chance is baseline_pr_auc
            homophily_ratio = h_fraud / baseline_pr_auc if baseline_pr_auc > 0 else 1.0
            
            # Newman's assortativity coefficient r
            # a_i = fraction of edge ends with label i
            # e_ii = fraction of edges between i and i
            e11_norm = e11 / tot
            e00_norm = e00 / tot
            e10_norm = e10 / tot
            a1 = e11_norm + 0.5 * e10_norm
            a0 = e00_norm + 0.5 * e10_norm
            r_assort = (e11_norm + e00_norm - (a1**2 + a0**2)) / (1.0 - (a1**2 + a0**2)) if (1.0 - (a1**2 + a0**2)) > 0 else 0.0
        else:
            h_fraud = 0.0
            homophily_ratio = 0.0
            r_assort = 0.0
            
        has_homophily = "YES" if h_fraud > baseline_pr_auc else "NO"
        
        homophily_results.append({
            "relation": r,
            "labeled_edges": tot,
            "e_11 (Fraud-Fraud)": e11,
            "e_10 (Fraud-Normal)": e10,
            "e_00 (Normal-Normal)": e00,
            "fraud_homophily_rate": round(h_fraud, 4),
            "chance_baseline": round(baseline_pr_auc, 4),
            "homophily_lift": round(homophily_ratio, 2),
            "newman_assortativity": round(r_assort, 4),
            "shows_positive_homophily": has_homophily
        })
        print(f"Relation {r}: Edges={tot:,} | E11={e11:,} | E10={e10:,} | Homophily={h_fraud:.4f} (Chance: {baseline_pr_auc:.4f}) | Lift={homophily_ratio:.2f}x | Homophily: {has_homophily}")

    df_homophily = pd.DataFrame(homophily_results)
    
    return df_feat_metrics, df_selection, df_homophily

if __name__ == "__main__":
    run_signal_diagnosis()
