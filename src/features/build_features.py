"""Pipeline to construct user behavioral features, graph features, and labeled feature matrix."""

import os
import time
import duckdb
import pandas as pd
import numpy as np
from pathlib import Path
from src.utils.logger import get_logger
from src.config import settings

logger = get_logger("FeaturePipeline")

def generate_behavioral_features(order_train_path: str = "data/raw/order_train.csv", output_path: str = "data/processed/user_behavior_train.parquet") -> str:
    """Aggregates user-level transaction dynamics from raw order_train.csv using DuckDB."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    if os.path.exists(output_path):
        logger.info(f"Behavioral features already exist at: {output_path}")
        return output_path

    logger.info(f"Extracting user behavioral features from {order_train_path}...")
    t0 = time.time()
    
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{settings.duckdb_memory_limit}'")
    con.execute("SET preserve_insertion_order=false")

    query = f"""
    COPY (
        SELECT
            id AS user_id,
            COUNT(*) AS transaction_count,
            COUNT(DISTINCT sku_id) AS unique_skus,
            COUNT(DISTINCT order_time) AS active_days,
            ROUND(COUNT(*)::DOUBLE / NULLIF(COUNT(DISTINCT order_time), 0), 4) AS transactions_per_active_day,

            -- r1 (Payment/Entity)
            COUNT(r1) AS r1_transaction_count,
            COUNT(DISTINCT r1) AS r1_unique_values,

            -- r3 (Identity)
            COUNT(r3) AS r3_transaction_count,
            COUNT(DISTINCT r3) AS r3_unique_values,

            -- r6 (Device/Wi-Fi)
            COUNT(r6) AS r6_transaction_count,
            COUNT(DISTINCT r6) AS r6_unique_values,

            -- r7 (Structural)
            COUNT(r7) AS r7_transaction_count,
            COUNT(DISTINCT r7) AS r7_unique_values,

            -- r8 (Behavioral)
            COUNT(r8) AS r8_transaction_count,
            COUNT(DISTINCT r8) AS r8_unique_values

        FROM read_csv_auto('{order_train_path}', header=true)
        GROUP BY id
    ) TO '{output_path}'
    (FORMAT PARQUET);
    """
    con.execute(query)
    logger.info(f"Generated user_behavior_train.parquet in {time.time()-t0:.1f}s ({os.path.getsize(output_path)/1024**2:.1f} MB)")
    return output_path

def build_labeled_dataset(
    behavior_path: str = "data/processed/user_behavior_train.parquet",
    node_path: str = "data/raw/node.csv",
    user_stats_path: str = "promo_dashboard/data/user_stats.parquet",
    output_path: str = "data/features/promoshield_labeled_features.parquet",
    max_users: int = 63179
) -> pd.DataFrame:
    """Joins behavioral features, graph structural features, and ground-truth labels.
    
    Matches the exact 63,179 users from Colab Phase 6/7.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    if os.path.exists(output_path):
        logger.info(f"Labeled features already exist at: {output_path}")
        return pd.read_parquet(output_path)

    logger.info("Constructing labeled feature dataset...")
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{settings.duckdb_memory_limit}'")

    # Join behavior features, node labels (0, 1), and graph structural features from user_stats
    query = f"""
    COPY (
        WITH labeled_nodes AS (
            SELECT id AS user_id, label
            FROM read_csv_auto('{node_path}', header=true)
            WHERE label IN (0, 1)
        ),
        graph_feats AS (
            SELECT 
                id AS user_id,
                degree,
                degree AS weighted_degree,
                r1_deg AS r1_degree,
                r3_deg AS r3_degree,
                r6_deg AS r6_degree,
                r7_deg AS r7_degree,
                r8_deg AS r8_degree,
                group_id AS community_id,
                group_size AS community_size,
                group_fraud_ratio AS naive_leaked_community_fraud_rate
            FROM read_parquet('{user_stats_path}')
        )
        SELECT 
            b.user_id,
            l.label,
            b.transaction_count,
            b.unique_skus,
            b.active_days,
            b.transactions_per_active_day,
            b.r1_transaction_count,
            b.r1_unique_values,
            b.r3_transaction_count,
            b.r3_unique_values,
            b.r6_transaction_count,
            b.r6_unique_values,
            b.r7_transaction_count,
            b.r7_unique_values,
            b.r8_transaction_count,
            b.r8_unique_values,
            g.degree,
            g.weighted_degree,
            g.r1_degree,
            g.r3_degree,
            g.r6_degree,
            g.r7_degree,
            g.r8_degree,
            g.community_id,
            g.community_size,
            g.naive_leaked_community_fraud_rate
        FROM read_parquet('{behavior_path}') b
        INNER JOIN labeled_nodes l ON b.user_id = l.user_id
        INNER JOIN graph_feats g ON b.user_id = g.user_id
        ORDER BY b.user_id
        LIMIT {max_users}
    ) TO '{output_path}'
    (FORMAT PARQUET);
    """
    con.execute(query)
    logger.info(f"Saved labeled feature dataset to {output_path} ({os.path.getsize(output_path)/1024**2:.1f} MB)")
    return pd.read_parquet(output_path)

if __name__ == "__main__":
    generate_behavioral_features()
    build_labeled_dataset()
