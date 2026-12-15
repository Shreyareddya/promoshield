import os
import zipfile
import pandas as pd
import numpy as np
import streamlit as st
from src.preprocessing import build_all_caches

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')
ZIP_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), '..', 'rasje-osfstorage-archive.zip')

@st.cache_data(show_spinner="Ensuring dataset caches are generated...")
def load_all_dataset_stats():
    os.makedirs(DATA_DIR, exist_ok=True)
    user_stats_path = os.path.join(DATA_DIR, 'user_stats.parquet')
    group_stats_path = os.path.join(DATA_DIR, 'group_stats.parquet')
    temporal_path = os.path.join(DATA_DIR, 'temporal_daily.parquet')
    edge_sample_path = os.path.join(DATA_DIR, 'edge_sample.parquet')

    if not (os.path.exists(user_stats_path) and os.path.exists(group_stats_path) and 
            os.path.exists(temporal_path) and os.path.exists(edge_sample_path)):
        # Run preprocessing to generate caches
        build_all_caches(ZIP_PATH, DATA_DIR)

    user_df = pd.read_parquet(user_stats_path)
    group_df = pd.read_parquet(group_stats_path)
    temporal_df = pd.read_parquet(temporal_path)
    edge_sample_df = pd.read_parquet(edge_sample_path)

    return user_df, group_df, temporal_df, edge_sample_df

@st.cache_data(show_spinner="Loading sample edge subgraph...")
def load_edge_sample():
    edge_sample_path = os.path.join(DATA_DIR, 'edge_sample.parquet')
    if os.path.exists(edge_sample_path):
        return pd.read_parquet(edge_sample_path)
    return pd.DataFrame()

def load_user_subgraph_edges(target_user_ids, max_edges=1000):
    """
    Dynamically fetch exact edges for a given list of user IDs directly from zip or cache.
    """
    user_set = set(target_user_ids)
    if not user_set:
        return pd.DataFrame()

    z = zipfile.ZipFile(ZIP_PATH)
    matched_edges = []
    
    for chunk in pd.read_csv(z.open('edge.csv'), chunksize=1000000, dtype={'src': np.int32, 'dst': np.int32}):
        mask = chunk['src'].isin(user_set) | chunk['dst'].isin(user_set)
        if mask.any():
            matched_edges.append(chunk[mask])
            if sum(len(x) for x in matched_edges) >= max_edges:
                break

    if matched_edges:
        res = pd.concat(matched_edges, ignore_index=True)
        return res.head(max_edges)
    return pd.DataFrame()
