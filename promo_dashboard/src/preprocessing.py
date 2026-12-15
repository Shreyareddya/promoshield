import zipfile
import os
import time
import pandas as pd
import numpy as np

def build_all_caches(zip_path, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    user_stats_path = os.path.join(output_dir, 'user_stats.parquet')
    group_stats_path = os.path.join(output_dir, 'group_stats.parquet')
    temporal_path = os.path.join(output_dir, 'temporal_daily.parquet')
    edge_sample_path = os.path.join(output_dir, 'edge_sample.parquet')

    if (os.path.exists(user_stats_path) and 
        os.path.exists(group_stats_path) and 
        os.path.exists(temporal_path) and 
        os.path.exists(edge_sample_path)):
        print("All cache files already exist!")
        return

    print("--- Starting Cache Generation ---")
    t_start = time.time()

    z = zipfile.ZipFile(zip_path)

    # 1. Load Node CSV
    print("[1/5] Loading nodes...")
    node_df = pd.read_csv(z.open('node.csv'), usecols=['id', 'label'], dtype={'id': np.int32, 'label': np.int8})
    num_nodes = len(node_df)
    labels = node_df['label'].values

    # 2. Process Edge CSV for Degree, Relation Degree, Union-Find
    print("[2/5] Processing edges & building graph stats...")
    degree = np.zeros(num_nodes, dtype=np.int32)
    rel_degrees = {f'r{i}': np.zeros(num_nodes, dtype=np.int32) for i in range(1, 9)}
    rel_has_edge = {f'r{i}': np.zeros(num_nodes, dtype=np.bool_) for i in range(1, 9)}

    parent = np.arange(num_nodes, dtype=np.int32)
    def find(i):
        path = []
        while parent[i] != i:
            path.append(i)
            i = parent[i]
        for node in path:
            parent[node] = i
        return i

    edge_sample_list = []
    sample_counter = 0

    for chunk in pd.read_csv(z.open('edge.csv'), chunksize=2000000, dtype={'src': np.int32, 'dst': np.int32}):
        srcs = chunk['src'].values
        dsts = chunk['dst'].values
        
        # Add to total degree
        np.add.at(degree, srcs, 1)
        np.add.at(degree, dsts, 1)

        # Union Find
        for s, d in zip(srcs, dsts):
            r_s = find(s)
            r_d = find(d)
            if r_s != r_d:
                parent[r_s] = r_d

        # Relation degrees
        for i in range(1, 9):
            col = f'r{i}_score'
            mask = (chunk[col].values > 0)
            if mask.any():
                np.add.at(rel_degrees[f'r{i}'], srcs[mask], 1)
                np.add.at(rel_degrees[f'r{i}'], dsts[mask], 1)
                rel_has_edge[f'r{i}'][srcs[mask]] = True
                rel_has_edge[f'r{i}'][dsts[mask]] = True

        # Sample edges for visualization (take edges involved with fraud or small groups)
        if sample_counter < 100000:
            sub_chunk = chunk.sample(n=min(20000, len(chunk)), random_state=42)
            edge_sample_list.append(sub_chunk)
            sample_counter += len(sub_chunk)

    print("Flattening components...")
    for i in range(num_nodes):
        find(i)

    # Calculate relation diversity
    rel_diversity = np.zeros(num_nodes, dtype=np.int8)
    for i in range(1, 9):
        rel_diversity += rel_has_edge[f'r{i}'].astype(np.int8)

    # 3. Process Transactions for User Activity & Temporal Aggregation
    print("[3/5] Processing transaction logs...")
    test_activity = np.zeros(num_nodes, dtype=np.int32)
    
    daily_records = []

    for chunk in pd.read_csv(z.open('Transactions/order_test.csv'), chunksize=2000000, 
                             dtype={'id': np.int32, 'sku_id': np.int32, 'order_time': 'category'}):
        valid_u = chunk['id'].values
        valid_u = valid_u[(valid_u >= 0) & (valid_u < num_nodes)]
        np.add.at(test_activity, valid_u, 1)

        # Group by order_time & label
        chunk['label'] = labels[chunk['id'].values]
        grp = chunk.groupby(['order_time', 'label']).agg(
            total_orders=('id', 'count'),
            unique_users=('id', 'nunique'),
            unique_skus=('sku_id', 'nunique')
        ).reset_index()
        grp['dataset_type'] = 'test'
        daily_records.append(grp)

    # 4. Group / Connected Component Aggregations
    print("[4/5] Computing component level stats...")
    node_df['degree'] = degree
    for i in range(1, 9):
        node_df[f'r{i}_deg'] = rel_degrees[f'r{i}']
    node_df['relation_diversity'] = rel_diversity
    node_df['activity_count'] = test_activity
    node_df['group_id'] = parent

    # Map labels to counts per group
    is_fraud = (node_df['label'].values == 1).astype(np.int32)
    is_normal = (node_df['label'].values == 0).astype(np.int32)
    is_unknown = (node_df['label'].values == -1).astype(np.int32)

    grp_agg = pd.DataFrame({'group_id': parent})
    grp_agg['group_size'] = 1
    grp_agg['fraud_cnt'] = is_fraud
    grp_agg['normal_cnt'] = is_normal
    grp_agg['unknown_cnt'] = is_unknown
    grp_agg['deg'] = degree
    grp_agg['act'] = test_activity

    group_summary = grp_agg.groupby('group_id').agg(
        group_size=('group_size', 'sum'),
        fraud_count=('fraud_cnt', 'sum'),
        normal_count=('normal_cnt', 'sum'),
        unknown_count=('unknown_cnt', 'sum'),
        total_degree=('deg', 'sum'),
        total_activity=('act', 'sum')
    ).reset_index()

    group_summary['is_fraud_group'] = group_summary['fraud_count'] > 0
    group_summary['fraud_ratio'] = (group_summary['fraud_count'] / group_summary['group_size']).astype(np.float32)
    group_summary['avg_degree'] = (group_summary['total_degree'] / group_summary['group_size']).astype(np.float32)
    group_summary['avg_activity'] = (group_summary['total_activity'] / group_summary['group_size']).astype(np.float32)

    # Merge group info back to node_df
    node_df = node_df.merge(
        group_summary[['group_id', 'group_size', 'fraud_count', 'normal_count', 'unknown_count', 'fraud_ratio']],
        on='group_id',
        how='left'
    )
    node_df.rename(columns={
        'fraud_count': 'group_fraud_count',
        'normal_count': 'group_normal_count',
        'unknown_count': 'group_unknown_count',
        'fraud_ratio': 'group_fraud_ratio'
    }, inplace=True)

    # Save user_stats parquet
    node_df.to_parquet(user_stats_path, index=False)
    print(f"Saved {user_stats_path} ({os.path.getsize(user_stats_path)/(1024*1024):.2f} MB)")

    # Save group_stats parquet
    group_summary.to_parquet(group_stats_path, index=False)
    print(f"Saved {group_stats_path} ({os.path.getsize(group_stats_path)/(1024*1024):.2f} MB)")

    # Save temporal daily
    temporal_df = pd.concat(daily_records, ignore_index=True)
    temporal_df.to_parquet(temporal_path, index=False)
    print(f"Saved {temporal_path} ({os.path.getsize(temporal_path)/(1024*1024):.2f} MB)")

    # Save edge sample
    edge_sample_df = pd.concat(edge_sample_list, ignore_index=True)
    edge_sample_df.to_parquet(edge_sample_path, index=False)
    print(f"Saved {edge_sample_path} ({os.path.getsize(edge_sample_path)/(1024*1024):.2f} MB)")

    print(f"--- Cache Generation Complete in {time.time()-t_start:.2f}s ---")

if __name__ == '__main__':
    build_all_caches('rasje-osfstorage-archive.zip', 'promo_dashboard/data')
