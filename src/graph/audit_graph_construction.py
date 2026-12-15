"""Step 2: Audit existing graph construction in capstone.py.
Quantifies the damage of grouping by relation_value alone vs (order_time, sku_id, relation_value)
and audits edge.csv against Colab rebuilt edges.
"""

import os
import duckdb
import pandas as pd
import numpy as np
from src.config import settings

def run_graph_audit():
    print("=== STEP 2: AUDITING GRAPH CONSTRUCTION ===")
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{settings.duckdb_memory_limit}'")
    
    order_train_path = "data/raw/order_train.csv"
    edge_csv_path = "data/raw/edge.csv"
    
    relations = ["r1", "r3", "r6", "r7", "r8"]
    audit_results = []
    
    print("\n1. Analyzing SKU and Temporal Spread per relation value in order_train.csv...")
    for r in relations:
        print(f"Auditing relation {r}...")
        query = f"""
        WITH rel_groups AS (
            SELECT
                {r} AS rel_val,
                COUNT(DISTINCT id) AS user_count,
                COUNT(DISTINCT sku_id) AS sku_count,
                COUNT(DISTINCT order_time) AS day_count,
                COUNT(*) AS txn_count
            FROM read_csv_auto('{order_train_path}', header=true)
            WHERE {r} IS NOT NULL
            GROUP BY {r}
            HAVING COUNT(DISTINCT id) BETWEEN 2 AND 50
        )
        SELECT
            '{r}' AS relation,
            COUNT(*) AS qualified_groups,
            ROUND(AVG(user_count), 2) AS avg_users_per_group,
            ROUND(AVG(sku_count), 2) AS avg_skus_per_group,
            MAX(sku_count) AS max_skus_per_group,
            ROUND(AVG(day_count), 2) AS avg_days_per_group,
            MAX(day_count) AS max_days_per_group,
            -- Groups spanning multiple SKUs
            COUNT(*) FILTER (WHERE sku_count > 1) AS groups_multi_sku,
            ROUND(COUNT(*) FILTER (WHERE sku_count > 1) * 100.0 / COUNT(*), 2) AS pct_multi_sku,
            -- Groups spanning multiple days
            COUNT(*) FILTER (WHERE day_count > 1) AS groups_multi_day,
            ROUND(COUNT(*) FILTER (WHERE day_count > 1) * 100.0 / COUNT(*), 2) AS pct_multi_day
        FROM rel_groups
        """
        df_r = con.execute(query).df()
        audit_results.append(df_r)
        row = df_r.iloc[0]
        print(f"  {r}: {row['qualified_groups']:,} groups. Multi-SKU: {row['pct_multi_sku']}% | Multi-Day: {row['pct_multi_day']}% | Avg SKUs: {row['avg_skus_per_group']} | Avg Days: {row['avg_days_per_group']}")

    df_audit = pd.concat(audit_results, ignore_index=True)
    
    print("\n2. Comparing edge counts: Provided edge.csv vs Colab Pruned Graph...")
    # Inspect edge.csv stats
    edge_stats_query = f"""
    SELECT
        COUNT(*) AS total_edges,
        COUNT(*) FILTER (WHERE r1_score > 0) AS r1_edges,
        COUNT(*) FILTER (WHERE r2_score > 0) AS r2_edges,
        COUNT(*) FILTER (WHERE r3_score > 0) AS r3_edges,
        COUNT(*) FILTER (WHERE r4_score > 0) AS r4_edges,
        COUNT(*) FILTER (WHERE r5_score > 0) AS r5_edges,
        COUNT(*) FILTER (WHERE r6_score > 0) AS r6_edges,
        COUNT(*) FILTER (WHERE r7_score > 0) AS r7_edges,
        COUNT(*) FILTER (WHERE r8_score > 0) AS r8_edges
    FROM read_csv_auto('{edge_csv_path}', header=true)
    """
    df_edge_csv = con.execute(edge_stats_query).df()
    print("edge.csv breakdown:")
    print(df_edge_csv.to_string(index=False))

    # Inspect user_stats degree distribution
    print("\n3. Inspecting Colab degree distribution (from promo_dashboard/data/user_stats.parquet)...")
    deg_query = """
    SELECT
        COUNT(*) AS total_users,
        ROUND(AVG(degree), 2) AS mean_degree,
        ROUND(MEDIAN(degree), 2) AS median_degree,
        MAX(degree) AS max_degree,
        ROUND(AVG(r7_deg), 2) AS mean_r7_deg,
        MAX(r7_deg) AS max_r7_deg,
        ROUND(AVG(r6_deg), 2) AS mean_r6_deg,
        MAX(r6_deg) AS max_r6_deg,
        COUNT(*) FILTER (WHERE degree > 100) AS hubs_deg_gt_100,
        COUNT(*) FILTER (WHERE degree > 500) AS hubs_deg_gt_500
    FROM read_parquet('promo_dashboard/data/user_stats.parquet')
    """
    df_deg = con.execute(deg_query).df()
    print("Colab graph degree distribution:")
    print(df_deg.to_string(index=False))

    return df_audit, df_edge_csv, df_deg

if __name__ == "__main__":
    run_graph_audit()
