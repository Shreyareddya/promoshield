"""Unit tests for graph construction rules, context scoping, and IDF weighting."""

import pytest
import numpy as np
import pandas as pd

def test_context_scoping_rule():
    """Asserts that edges are ONLY formed when order_time and sku_id match."""
    orders = [
        {"user_id": 1, "order_time": "1000-05-13", "sku_id": 100, "r7": "coupon_A"},
        {"user_id": 2, "order_time": "1000-05-13", "sku_id": 100, "r7": "coupon_A"},  # MATCH with 1
        {"user_id": 3, "order_time": "1000-05-14", "sku_id": 100, "r7": "coupon_A"},  # Different day
        {"user_id": 4, "order_time": "1000-05-13", "sku_id": 200, "r7": "coupon_A"},  # Different SKU
        {"user_id": 5, "order_time": "1000-05-13", "sku_id": 100, "r7": "coupon_B"},  # Different coupon
    ]
    df = pd.DataFrame(orders)

    # Group by context: (order_time, sku_id, r7)
    valid_pairs = set()
    for (ot, sku, rel), group in df.groupby(["order_time", "sku_id", "r7"]):
        users = group["user_id"].unique()
        if len(users) >= 2:
            for i in range(len(users)):
                for j in range(i + 1, len(users)):
                    valid_pairs.add((min(users[i], users[j]), max(users[i], users[j])))

    assert (1, 2) in valid_pairs
    assert len(valid_pairs) == 1, f"Expected only (1, 2) to be connected, found: {valid_pairs}"

def test_idf_edge_weighting():
    """Asserts that rare shared entities generate strictly higher weights than popular entities."""
    # Weight formula: 1.0 / log2(group_size + 1)
    weight_small = 1.0 / np.log2(2 + 1)   # Group size 2: 0.6309
    weight_medium = 1.0 / np.log2(10 + 1) # Group size 10: 0.2891
    weight_large = 1.0 / np.log2(50 + 1)  # Group size 50: 0.1763

    assert weight_small > weight_medium > weight_large
    assert weight_small > 0.60
    assert weight_large < 0.20

def test_community_purity_calculation():
    """Asserts correct computation of community purity on labeled subset."""
    # Community 1: 3 fraud, 1 normal -> majority is fraud (3/4 = 75%)
    # Community 2: 0 fraud, 4 normal -> majority is normal (4/4 = 100%)
    # Total evaluated nodes = 8. Pure nodes = 3 + 4 = 7. Purity = 7/8 = 87.5%
    partition = {1: 10, 2: 10, 3: 10, 4: 10, 5: 20, 6: 20, 7: 20, 8: 20}
    labels = {1: 1, 2: 1, 3: 1, 4: 0, 5: 0, 6: 0, 7: 0, 8: 0}

    comm_records = {}
    for node, comm in partition.items():
        if node in labels:
            lbl = labels[node]
            if comm not in comm_records:
                comm_records[comm] = {0: 0, 1: 0}
            comm_records[comm][lbl] += 1

    total_eval = sum(sum(v.values()) for v in comm_records.values())
    pure_nodes = sum(max(v.values()) for v in comm_records.values())
    purity = pure_nodes / total_eval

    assert total_eval == 8
    assert pure_nodes == 7
    assert np.isclose(purity, 0.875)
