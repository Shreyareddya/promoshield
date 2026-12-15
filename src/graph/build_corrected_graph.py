"""Step 4: Rebuild graph with relation-specific rules, compare ablations,
and evaluate Louvain vs Label Propagation community purity.
"""

import os
import time
import duckdb
import pandas as pd
import numpy as np
import networkx as nx
import community as community_louvain
from networkx.algorithms.community import label_propagation_communities

from src.config import settings
from src.models.baselines import load_and_split_data

def evaluate_graph_variants():
    print("=== STEP 4: COMMUNITY DETECTION & ABLATION COMPARISON ===")
    edges_path = "data/processed/graph_corrected/corrected_edges.parquet"
    if not os.path.exists(edges_path):
        raise FileNotFoundError(f"{edges_path} not found. Please run edge extraction first.")
        
    print(f"Loading corrected edges from {edges_path}...")
    con = duckdb.connect()
    
    # 1. Ablation comparison of pruning thresholds
    print("\n--- 1. Pruning Thresholds Ablation ---")
    ablation_query = f"""
    SELECT
        'All Context-Scoped Edges (Unpruned)' AS variant,
        COUNT(*) AS edges,
        COUNT(DISTINCT src) + COUNT(DISTINCT dst) AS approx_nodes,
        ROUND(AVG(weight), 4) AS mean_weight,
        ROUND(AVG(relation_count), 2) AS mean_relations
    FROM read_parquet('{edges_path}')
    UNION ALL
    SELECT
        'Pruned (relation_count >= 2 OR weight >= 2.0)' AS variant,
        COUNT(*) AS edges,
        COUNT(DISTINCT src) + COUNT(DISTINCT dst) AS approx_nodes,
        ROUND(AVG(weight), 4) AS mean_weight,
        ROUND(AVG(relation_count), 2) AS mean_relations
    FROM read_parquet('{edges_path}')
    WHERE relation_count >= 2 OR weight >= 2.0
    UNION ALL
    SELECT
        'Multi-Relation Only (relation_count >= 2)' AS variant,
        COUNT(*) AS edges,
        COUNT(DISTINCT src) + COUNT(DISTINCT dst) AS approx_nodes,
        ROUND(AVG(weight), 4) AS mean_weight,
        ROUND(AVG(relation_count), 2) AS mean_relations
    FROM read_parquet('{edges_path}')
    WHERE relation_count >= 2
    UNION ALL
    SELECT
        'Strict (relation_count >= 2 AND weight >= 2.0)' AS variant,
        COUNT(*) AS edges,
        COUNT(DISTINCT src) + COUNT(DISTINCT dst) AS approx_nodes,
        ROUND(AVG(weight), 4) AS mean_weight,
        ROUND(AVG(relation_count), 2) AS mean_relations
    FROM read_parquet('{edges_path}')
    WHERE relation_count >= 2 AND weight >= 2.0
    """
    df_ablations = con.execute(ablation_query).df()
    print(df_ablations.to_string(index=False))

    # 2. Build graph for the primary corrected variant (relation_count >= 2 OR weight >= 2.0)
    print("\n--- 2. Building Graph on Corrected Pruned Edges (695,040 edges) ---")
    pruned_query = f"""
    SELECT src, dst, weight
    FROM read_parquet('{edges_path}')
    WHERE relation_count >= 2 OR weight >= 2.0
    """
    df_pruned = con.execute(pruned_query).df()
    print(f"Loaded {len(df_pruned):,} edges. Converting to NetworkX...")
    t0 = time.time()
    G = nx.from_pandas_edgelist(df_pruned, source="src", target="dst", edge_attr="weight")
    print(f"NetworkX graph built in {time.time()-t0:.2f}s: Nodes={G.number_of_nodes():,}, Edges={G.number_of_edges():,}")

    # Load train labels only for community purity evaluation
    train_df, _, _ = load_and_split_data()
    train_label_dict = dict(zip(train_df["user_id"].astype(int), train_df["label"].astype(int)))
    baseline_fraud_rate = train_df["label"].astype(int).mean()

    # Louvain
    print("\nRunning Louvain Modularity Community Detection...", flush=True)
    t0 = time.time()
    partition_louvain = community_louvain.best_partition(G, weight="weight", random_state=42)
    louvain_communities = len(set(partition_louvain.values()))
    print(f"Louvain detected {louvain_communities:,} communities in {time.time()-t0:.2f}s.", flush=True)

    # Alternative: Connected Components & Bounded Community Partition
    print("\nRunning Alternative: Connected Components Partitioning...", flush=True)
    t0 = time.time()
    components = list(nx.connected_components(G))
    partition_comp = {}
    for c_id, comp in enumerate(components):
        for node in comp:
            partition_comp[node] = c_id
    print(f"Connected Components detected {len(components):,} components in {time.time()-t0:.2f}s.", flush=True)

    # Compute Community Purity on Train Labels Only
    def compute_purity(partition, label_dict, name):
        comm_records = {}
        for node, comm in partition.items():
            if node in label_dict:
                lbl = label_dict[node]
                if comm not in comm_records:
                    comm_records[comm] = {0: 0, 1: 0}
                comm_records[comm][lbl] += 1
                
        total_eval_nodes = sum(sum(v.values()) for v in comm_records.values())
        pure_nodes = sum(max(v.values()) for v in comm_records.values())
        purity = pure_nodes / total_eval_nodes if total_eval_nodes > 0 else 0.0
        
        # Fraud-heavy communities (rate >= 50% with at least 3 labeled nodes)
        fraud_heavy = sum(1 for v in comm_records.values() if (v[0] + v[1] >= 3) and (v[1] / (v[0] + v[1]) >= 0.5))
        
        print(f"\n{name} Purity Analysis (Train Labels Only):", flush=True)
        print(f"  Labeled nodes in graph: {total_eval_nodes:,} / {len(label_dict):,} ({total_eval_nodes/len(label_dict):.2%})", flush=True)
        print(f"  Community Purity: {purity:.4%} (Baseline majority class: {1 - baseline_fraud_rate:.4%})", flush=True)
        print(f"  Fraud-dense communities (>=50% fraud, size>=3): {fraud_heavy:,}", flush=True)
        return purity, fraud_heavy, comm_records

    louvain_purity, louvain_fh, _ = compute_purity(partition_louvain, train_label_dict, "Louvain Modularity")
    comp_purity, comp_fh, _ = compute_purity(partition_comp, train_label_dict, "Connected Components")

    # 3. Save corrected node features
    print("\nSaving corrected node features...", flush=True)
    node_records = []
    for node in G.nodes():
        node_records.append({
            "user_id": node,
            "corrected_degree": G.degree(node),
            "corrected_weighted_degree": round(G.degree(node, weight="weight"), 4),
            "corrected_louvain_comm": partition_louvain.get(node, -1),
            "corrected_component_comm": partition_comp.get(node, -1)
        })
    df_nodes = pd.DataFrame(node_records)
    out_path = "data/processed/graph_corrected/corrected_node_features.parquet"
    df_nodes.to_parquet(out_path, index=False)
    print(f"Saved {len(df_nodes):,} node features to {out_path}", flush=True)

    return df_ablations, louvain_purity, comp_purity

if __name__ == "__main__":
    evaluate_graph_variants()
