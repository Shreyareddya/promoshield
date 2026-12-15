"""Unit Tests for Leakage Safeguards & Out-of-Fold Target Encoding."""

import pytest
import numpy as np
import pandas as pd
from src.features.target_encoding import OutOfFoldCommunityEncoder, compute_leave_one_out_neighbor_risk

def test_no_self_label_contribution_in_loo():
    """CRITICAL TEST: In Leave-One-Out (LOO), flipping a user's own label has mathematically ZERO impact on their encoded value."""
    np.random.seed(42)
    n_samples = 300
    communities = np.random.choice([101, 102, 103], size=n_samples)
    labels = np.random.choice([0, 1], size=n_samples, p=[0.7, 0.3])
    
    df1 = pd.DataFrame({"community_id": communities, "label": labels})
    
    encoder1 = OutOfFoldCommunityEncoder(strategy="leave_one_out", alpha=10.0, random_state=42)
    loo1 = encoder1.fit_transform_train(df1)
    
    # Pick user at index 10 who has label 0
    target_idx = 10
    df1.loc[target_idx, "label"] = 0
    val_before = encoder1.fit_transform_train(df1).iloc[target_idx]
    
    # Flip user's label to 1
    df2 = df1.copy()
    df2.loc[target_idx, "label"] = 1
    encoder2 = OutOfFoldCommunityEncoder(strategy="leave_one_out", alpha=10.0, random_state=42)
    val_after = encoder2.fit_transform_train(df2).iloc[target_idx]
    
    # Assert exact numerical equality: self label cannot contribute
    assert np.isclose(val_before, val_after, atol=1e-5), (
        f"LOO Leakage detected: before={val_before}, after={val_after}"
    )

def test_no_self_label_contribution_in_k_fold():
    """CRITICAL TEST: In K-fold OOF with fixed splits, user i's value is calculated strictly from other folds."""
    np.random.seed(42)
    n_samples = 500
    communities = np.random.choice([101, 102, 103], size=n_samples)
    labels = np.random.choice([0, 1], size=n_samples, p=[0.7, 0.3])
    
    df1 = pd.DataFrame({"community_id": communities, "label": labels})
    encoder1 = OutOfFoldCommunityEncoder(strategy="k_fold", n_splits=5, alpha=10.0, random_state=42)
    val_before = encoder1.fit_transform_train(df1).iloc[50]
    
    df2 = df1.copy()
    df2.loc[50, "label"] = 1 - df2.loc[50, "label"]  # Flip label
    encoder2 = OutOfFoldCommunityEncoder(strategy="k_fold", n_splits=5, alpha=10.0, random_state=42)
    val_after = encoder2.fit_transform_train(df2).iloc[50]
    
    assert np.isclose(val_before, val_after, atol=1e-5), (
        f"K-Fold OOF Leakage detected: before={val_before}, after={val_after}"
    )

def test_eval_transform_uses_only_train_statistics():
    """Asserts that validation/test partitions only receive training statistics and ignore eval labels."""
    df_train = pd.DataFrame({
        "community_id": [1, 1, 2, 2],
        "label": [1, 1, 0, 0]  # Comm 1 high fraud, Comm 2 0 fraud
    })
    
    encoder = OutOfFoldCommunityEncoder(strategy="leave_one_out", alpha=1.0, random_state=42)
    encoder.fit_transform_train(df_train)
    
    # Eval set: Community 1 with 0 fraud, Community 2 with 100% fraud, Community 3 (unseen)
    df_val = pd.DataFrame({
        "community_id": [1, 2, 3],
        "label": [0, 1, 1]
    })
    
    val_encoded = encoder.transform_eval(df_val)
    
    assert val_encoded.iloc[0] > val_encoded.iloc[1]
    assert np.isclose(val_encoded.iloc[2], encoder.global_train_prior_, atol=1e-5)

def test_neighbor_risk_excludes_self_and_eval_neighbors():
    """Asserts that neighbor risk excludes self and ignores val/test neighbor labels."""
    user_ids = np.array([1, 2, 3])
    labels = np.array([1, 0, 1])  # User 1 is fraud, user 2 is normal, user 3 is fraud
    is_train_mask = np.array([True, True, False])  # User 3 is in test set!
    
    adj = {
        1: [2, 3],  # User 1 connected to 2 (train) and 3 (test)
        2: [1],
        3: [1]
    }
    
    risk = compute_leave_one_out_neighbor_risk(
        user_ids=user_ids,
        user_labels=labels,
        adjacency_list=adj,
        is_train_mask=is_train_mask,
        global_prior=0.2,
        alpha=1.0
    )
    
    # For User 1, neighbor 3 is in test and MUST be ignored. Only neighbor 2 (train label 0) is considered.
    # Expected: (0 + 1.0 * 0.2) / (1 + 1.0) = 0.2 / 2 = 0.10
    assert np.isclose(risk[0], 0.10, atol=1e-4)
