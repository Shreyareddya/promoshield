"""Strict Leakage-Free Target Encoding for Community and Graph Features.

Implements K-Fold Out-of-Fold (OOF) target encoding and Leave-One-Out (LOO)
target encoding for training partitions, and full-train aggregate mapping
for validation/testing partitions.
Guarantees that a user's own label NEVER contributes to their own feature.
"""

from typing import Tuple, Dict, Any, Optional, Literal
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

class OutOfFoldCommunityEncoder:
    """Out-of-Fold / Leave-One-Out Bayesian Smoothed Target Encoder.
    
    Prevents self-label contamination and target leakage.
    - Training data: Encoded via Leave-One-Out (LOO) or K-Fold OOF.
    - Val/Test data: Encoded using full aggregate statistics from the training set.
    """
    
    def __init__(
        self,
        group_col: str = "community_id",
        target_col: str = "label",
        strategy: Literal["leave_one_out", "k_fold"] = "leave_one_out",
        n_splits: int = 5,
        alpha: float = 10.0,
        random_state: int = 42
    ):
        self.group_col = group_col
        self.target_col = target_col
        self.strategy = strategy
        self.n_splits = n_splits
        self.alpha = float(alpha)
        self.random_state = random_state
        
        self.global_train_prior_: float = 0.0
        self.train_group_stats_: Dict[Any, Tuple[int, int]] = {}  # group_id -> (fraud_count, total_count)
        self.train_group_rates_: Dict[Any, float] = {}
        self.is_fitted_: bool = False

    def fit_transform_train(self, df_train: pd.DataFrame) -> pd.Series:
        """Computes leakage-free smoothed fraud rates for training nodes.
        
        Guarantees that for any node i, node i's own target y_i is mathematically excluded
        from both community aggregations and global prior statistics.
        """
        df = df_train.copy()
        y = df[self.target_col].astype(np.float64).values
        groups = df[self.group_col].values
        n_rows = len(df)
        
        total_fraud = float(np.sum(y == 1))
        self.global_train_prior_ = float(total_fraud / n_rows) if n_rows > 0 else 0.0
        
        full_agg = df.groupby(self.group_col)[self.target_col].agg(["sum", "count"])
        group_sum_map = full_agg["sum"].to_dict()
        group_count_map = full_agg["count"].to_dict()
        
        for grp, row in full_agg.iterrows():
            f_count = int(row["sum"])
            t_count = int(row["count"])
            self.train_group_stats_[grp] = (f_count, t_count)
            self.train_group_rates_[grp] = float(
                (f_count + self.alpha * self.global_train_prior_) / (t_count + self.alpha)
            )

        if self.strategy == "leave_one_out":
            # Pure Leave-One-Out (LOO) encoding:
            # sum_loo = group_sum - y_i
            # count_loo = group_count - 1
            # prior_loo = (total_fraud - y_i) / (n_rows - 1)
            # rate = (sum_loo + alpha * prior_loo) / (count_loo + alpha)
            loo_rates = np.empty(n_rows, dtype=np.float32)
            denom_prior = max(1, n_rows - 1)
            
            for idx in range(n_rows):
                grp = groups[idx]
                y_i = y[idx]
                g_sum = group_sum_map[grp]
                g_cnt = group_count_map[grp]
                
                sum_loo = g_sum - y_i
                cnt_loo = g_cnt - 1
                prior_loo = (total_fraud - y_i) / denom_prior
                
                if cnt_loo <= 0:
                    loo_rates[idx] = prior_loo
                else:
                    loo_rates[idx] = (sum_loo + self.alpha * prior_loo) / (cnt_loo + self.alpha)
                    
            self.is_fitted_ = True
            return pd.Series(loo_rates, index=df_train.index, name=f"{self.group_col}_fraud_rate_oof")

        elif self.strategy == "k_fold":
            oof_rates = np.full(n_rows, fill_value=self.global_train_prior_, dtype=np.float32)
            kf = KFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
            
            for train_fold_idx, val_fold_idx in kf.split(df):
                train_sub_df = df.iloc[train_fold_idx]
                fold_agg = train_sub_df.groupby(self.group_col)[self.target_col].agg(["sum", "count"])
                fold_prior = float(np.mean(train_sub_df[self.target_col] == 1))
                
                smoothed_rates = (fold_agg["sum"] + self.alpha * fold_prior) / (fold_agg["count"] + self.alpha)
                smoothed_map = smoothed_rates.to_dict()
                
                val_groups = groups[val_fold_idx]
                oof_rates[val_fold_idx] = [smoothed_map.get(g, fold_prior) for g in val_groups]
                
            self.is_fitted_ = True
            return pd.Series(oof_rates, index=df_train.index, name=f"{self.group_col}_fraud_rate_oof")
        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")

    def transform_eval(self, df_eval: pd.DataFrame) -> pd.Series:
        """Transforms validation or test partitions using full training priors only."""
        if not self.is_fitted_:
            raise RuntimeError("Encoder must be fitted on training data before transforming eval data.")
            
        groups = df_eval[self.group_col].values
        rates = [self.train_group_rates_.get(g, self.global_train_prior_) for g in groups]
        return pd.Series(rates, index=df_eval.index, name=f"{self.group_col}_fraud_rate_oof", dtype=np.float32)

def compute_leave_one_out_neighbor_risk(
    user_ids: np.ndarray,
    user_labels: np.ndarray,
    adjacency_list: Dict[int, list],
    is_train_mask: np.ndarray,
    global_prior: float = 0.223,
    alpha: float = 5.0
) -> np.ndarray:
    """Computes Leave-One-Out neighbor fraud rate strictly using labeled training neighbors."""
    id_to_idx = {uid: idx for idx, uid in enumerate(user_ids)}
    neighbor_risk = np.full(len(user_ids), fill_value=global_prior, dtype=np.float32)
    
    for idx, uid in enumerate(user_ids):
        neighbors = adjacency_list.get(uid, [])
        train_neighbor_labels = []
        
        for n_id in neighbors:
            if n_id == uid:
                continue  # Never include self
            n_idx = id_to_idx.get(n_id)
            if n_idx is not None and is_train_mask[n_idx]:
                train_neighbor_labels.append(user_labels[n_idx])
                
        if train_neighbor_labels:
            fraud_count = sum(train_neighbor_labels)
            total_count = len(train_neighbor_labels)
            smoothed = (fraud_count + alpha * global_prior) / (total_count + alpha)
            neighbor_risk[idx] = smoothed
        else:
            neighbor_risk[idx] = global_prior
            
    return neighbor_risk
