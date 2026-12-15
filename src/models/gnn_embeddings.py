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
    
    # Save embeddings to parquet
    emb_cols = [f"gnn_emb_{i}" for i in range(all_embeddings.shape[1])]
    df_emb = pd.DataFrame(all_embeddings.cpu().numpy(), columns=emb_cols)
    df_emb["user_id"] = full_labeled["user_id"].values
    
    out_path = "data/processed/gnn_embeddings.parquet"
    df_emb.to_parquet(out_path, index=False)
    logger.info(f"Saved {len(df_emb):,} GNN embeddings (32-dim) to {out_path}")
    
    return test_pr, test_auc

if __name__ == "__main__":
    train_and_extract_gnn()
