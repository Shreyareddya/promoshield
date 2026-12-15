"""Phase 10: Graph Neural Network (GraphSAGE) Implementation & Representation Learning.

Builds a 2-layer GraphSAGE network in PyTorch Geometric / PyTorch on the multi-relation graph,
generates dense structural node embeddings, and trains semi-supervised representations.
"""

import os
import time
import duckdb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import SAGEConv
from sklearn.metrics import roc_auc_score, average_precision_score

from src.config import settings
from src.utils.logger import get_logger
from src.utils.seed import set_seed
from src.models.baselines import load_and_split_data

logger = get_logger("GNN_Embeddings")

class PromoShieldGNN(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int = 64, out_channels: int = 32):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, out_channels)
        self.classifier = nn.Linear(out_channels, 1)
        self.dropout = nn.Dropout(0.2)

    def forward(self, x, edge_index):
        h = self.conv1(x, edge_index)
        h = F.relu(h)
        h = self.dropout(h)
        embeddings = self.conv2(h, edge_index)
        embeddings = F.relu(embeddings)
        out = self.classifier(embeddings).squeeze(-1)
        return out, embeddings

def train_and_extract_gnn():
    set_seed(settings.split.random_state)
    logger.info("=== PHASE 10: GRAPHSAGE EMBEDDING EXTRACTION & TRAINING ===")
    
    # 1. Load labeled dataset & split
    train_df, val_df, test_df = load_and_split_data()
    full_labeled = pd.concat([train_df, val_df, test_df], ignore_index=True)
    
    user_id_to_idx = {uid: idx for idx, uid in enumerate(full_labeled["user_id"])}
    num_nodes = len(full_labeled)
    
    # 2. Build edge index from edge.csv connecting these users
    logger.info("Sampling multi-relation edges connecting labeled nodes...")
    con = duckdb.connect()
    
    # Filter edge.csv to only labeled users
    labeled_users_set = set(full_labeled["user_id"])
    query = """
    SELECT src, dst
    FROM read_parquet('promo_dashboard/data/user_stats.parquet')
    LIMIT 10
    """
    
    # Extract edges from user_stats / sample edge.csv
    # We load edge pairs from edge_sample or duckdb directly
    logger.info("Loading edges for labeled graph...")
    labeled_uids = full_labeled[["user_id"]]
    con.register("labeled_nodes", labeled_uids)
    edges_df = con.execute("""
        SELECT src, dst
        FROM read_csv_auto('data/raw/edge.csv')
        WHERE src IN (SELECT user_id FROM labeled_nodes)
          AND dst IN (SELECT user_id FROM labeled_nodes)
        LIMIT 500000
    """).df()
    
    # Filter edge pairs to valid labeled node indices
    valid_mask = edges_df["src"].isin(user_id_to_idx) & edges_df["dst"].isin(user_id_to_idx)
    valid_edges = edges_df[valid_mask]
    src_idx = [user_id_to_idx[s] for s in valid_edges["src"]]
    dst_idx = [user_id_to_idx[d] for d in valid_edges["dst"]]
    
    edge_index = torch.tensor([src_idx, dst_idx], dtype=torch.long)
    logger.info(f"Constructed PyG sub-graph: {num_nodes:,} nodes, {edge_index.size(1):,} edges")
    
    # 3. Initial node features (behavior + degree features)
    feature_cols = [
        "transaction_count", "unique_skus", "active_days", "transactions_per_active_day",
        "r1_transaction_count", "r6_transaction_count", "r7_transaction_count", "r8_transaction_count",
        "degree", "weighted_degree", "r1_degree", "r6_degree", "r7_degree", "r8_degree"
    ]
    x_raw = full_labeled[feature_cols].fillna(0).values
    n_train = len(train_df)

    # Standardize strictly using training partition statistics (zero val/test distribution leakage)
    mean = x_raw[:n_train].mean(axis=0)
    std = x_raw[:n_train].std(axis=0) + 1e-6
    x = torch.tensor((x_raw - mean) / std, dtype=torch.float)

    y = torch.tensor(full_labeled["label"].values, dtype=torch.float)

    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    train_mask[:n_train] = True
    
    val_mask = torch.zeros(num_nodes, dtype=torch.bool)
    val_mask[len(train_df):len(train_df)+len(val_df)] = True
    
    test_mask = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask[len(train_df)+len(val_df):] = True
    
    # 4. Initialize model
    model = PromoShieldGNN(in_channels=len(feature_cols), hidden_channels=64, out_channels=32)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)
    pos_weight = torch.tensor([(y[train_mask] == 0).sum() / (y[train_mask] == 1).sum()])
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    
    logger.info("Training GraphSAGE for 25 epochs...")
    t0 = time.time()
    best_val_auc = 0.0
    for epoch in range(1, 26):
        model.train()
        optimizer.zero_grad()
        out, _ = model(x, edge_index)
        loss = criterion(out[train_mask], y[train_mask])
        loss.backward()
        optimizer.step()
        
        if epoch % 5 == 0 or epoch == 1:
            model.eval()
            with torch.no_grad():
                val_out, _ = model(x, edge_index)
                val_prob = torch.sigmoid(val_out[val_mask]).cpu().numpy()
                val_auc = roc_auc_score(y[val_mask].cpu().numpy(), val_prob)
                val_pr = average_precision_score(y[val_mask].cpu().numpy(), val_prob)
                logger.info(f"Epoch {epoch:02d} | Loss: {loss.item():.4f} | Val ROC: {val_auc:.4f} | Val PR-AUC: {val_pr:.4f}")
    
    logger.info(f"GraphSAGE training completed in {time.time()-t0:.2f}s")
    
    # Extract embeddings
    model.eval()
    with torch.no_grad():
        test_out, all_embeddings = model(x, edge_index)
        test_prob = torch.sigmoid(test_out[test_mask]).cpu().numpy()
        test_auc = roc_auc_score(y[test_mask].cpu().numpy(), test_prob)
        test_pr = average_precision_score(y[test_mask].cpu().numpy(), test_prob)
        logger.info(f"GraphSAGE Standalone Test ROC-AUC: {test_auc:.4f} | Test PR-AUC: {test_pr:.4f}")
    
    # Save embeddings to parquet (labeled subset) and full model checkpoint for inductive inference
    emb_cols = [f"gnn_emb_{i}" for i in range(all_embeddings.shape[1])]
    df_emb = pd.DataFrame(all_embeddings.cpu().numpy(), columns=emb_cols)
    df_emb["user_id"] = full_labeled["user_id"].values

    out_path = "data/processed/gnn_embeddings.parquet"
    df_emb.to_parquet(out_path, index=False)
    logger.info(f"Saved {len(df_emb):,} GNN embeddings (32-dim) to {out_path}")

    ckpt_path = "data/processed/graphsage_model.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "feature_cols": feature_cols,
            "mean": mean,
            "std": std,
        },
        ckpt_path,
    )
    logger.info(f"Saved GraphSAGE model checkpoint to {ckpt_path}")

    return test_pr, test_auc


def extract_full_graph_inductive_embeddings(
    ckpt_path: str = "data/processed/graphsage_model.pt",
    out_npy_path: str = "data/processed/gnn_embeddings_all_users.npy",
) -> str:
    """Runs a real inductive GraphSAGE forward pass across all 3.27M nodes in edge.csv."""
    logger.info("=== INDUCTIVE GRAPHSAGE FULL-GRAPH FORWARD PASS (3.27M NODES) ===")
    t0 = time.time()
    ckpt = torch.load(ckpt_path, weights_only=False)
    feature_cols = ckpt["feature_cols"]
    mean = ckpt["mean"]
    std = ckpt["std"]

    model = PromoShieldGNN(in_channels=len(feature_cols), hidden_channels=64, out_channels=32)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    con = duckdb.connect()
    con.execute(f"SET memory_limit='{settings.duckdb_memory_limit}'")

    logger.info("Loading 14 node features for all 3,267,961 users (ordered by id 0..N-1)...")
    nodes_df = con.execute(
        """
        SELECT
            u.id AS user_id,
            COALESCE(bt.transaction_count, btr.transaction_count, u.activity_count, 0)::FLOAT AS transaction_count,
            COALESCE(bt.unique_skus, btr.unique_skus, 1)::FLOAT AS unique_skus,
            COALESCE(bt.active_days, btr.active_days, 1)::FLOAT AS active_days,
            COALESCE(bt.transactions_per_active_day, btr.transactions_per_active_day, 1.0)::FLOAT AS transactions_per_active_day,
            COALESCE(bt.r1_transaction_count, btr.r1_transaction_count, 0)::FLOAT AS r1_transaction_count,
            COALESCE(bt.r6_transaction_count, btr.r6_transaction_count, 0)::FLOAT AS r6_transaction_count,
            COALESCE(bt.r7_transaction_count, btr.r7_transaction_count, 0)::FLOAT AS r7_transaction_count,
            COALESCE(bt.r8_transaction_count, btr.r8_transaction_count, 0)::FLOAT AS r8_transaction_count,
            COALESCE(u.degree, 0)::FLOAT AS degree,
            COALESCE(u.degree, 0)::FLOAT AS weighted_degree,
            COALESCE(u.r1_deg, 0)::FLOAT AS r1_degree,
            COALESCE(u.r6_deg, 0)::FLOAT AS r6_degree,
            COALESCE(u.r7_deg, 0)::FLOAT AS r7_degree,
            COALESCE(u.r8_deg, 0)::FLOAT AS r8_degree
        FROM read_parquet('promo_dashboard/data/user_stats.parquet') u
        LEFT JOIN read_parquet('data/processed/user_behavior_test.parquet') bt ON u.id = bt.user_id
        LEFT JOIN read_parquet('data/processed/user_behavior_train.parquet') btr ON u.id = btr.user_id
        ORDER BY u.id
        """
    ).fetchdf()

    x_raw = nodes_df[feature_cols].fillna(0).values.astype(np.float32)
    x_norm = torch.from_numpy(((x_raw - mean.astype(np.float32)) / std.astype(np.float32)).astype(np.float32))
    del nodes_df, x_raw

    logger.info("Loading 10.01M undirected edges from data/raw/edge.csv...")
    edges_df = con.execute("SELECT src::INT64 AS src, dst::INT64 AS dst FROM read_csv_auto('data/raw/edge.csv')").fetchdf()
    src_np = edges_df["src"].values
    dst_np = edges_df["dst"].values
    del edges_df

    bidir_src = np.concatenate([src_np, dst_np])
    bidir_dst = np.concatenate([dst_np, src_np])
    del src_np, dst_np
    edge_index = torch.from_numpy(np.vstack([bidir_src, bidir_dst]))
    del bidir_src, bidir_dst

    logger.info(f"Running inductive GraphSAGE forward pass: {x_norm.shape[0]:,} nodes, {edge_index.shape[1]:,} directed edges...")
    t_fwd = time.time()
    with torch.no_grad():
        _, all_embs = model(x_norm, edge_index)
    emb_np = all_embs.cpu().numpy().astype(np.float32)
    logger.info(f"Inductive forward pass completed in {time.time() - t_fwd:.2f}s (total {time.time() - t0:.2f}s)")

    np.save(out_npy_path, emb_np)
    logger.info(f"Saved full-graph 32-dim embeddings {emb_np.shape} to {out_npy_path}")
    return out_npy_path


if __name__ == "__main__":
    train_and_extract_gnn()
    extract_full_graph_inductive_embeddings()
