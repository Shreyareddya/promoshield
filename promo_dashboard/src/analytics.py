import pandas as pd
import numpy as np

def get_candidate_feature_matrix():
    """
    Returns verified candidate feature engineering matrix based ONLY on fields actually present in the dataset.
    """
    features = [
        {
            "Feature": "user_degree",
            "Definition": "Total number of connected users across all relation types",
            "Data Source": "edge.csv (src/dst counts)",
            "Available?": "Yes",
            "Possible Fraud Signal": "High degree indicates dense multi-account clusters"
        },
        {
            "Feature": "relation_diversity",
            "Definition": "Count of unique relation types (out of 8) linked to the user",
            "Data Source": "edge.csv (r1_score..r8_score non-zeros)",
            "Available?": "Yes",
            "Possible Fraud Signal": "Fraudsters share multiple relation types (IP, Wi-Fi, device, payment)"
        },
        {
            "Feature": "r6_degree",
            "Definition": "Number of degree links via relation r6 (dominant shared entity)",
            "Data Source": "edge.csv (r6_score > 0)",
            "Available?": "Yes",
            "Possible Fraud Signal": "Mass accounts linked through shared network/device infrastructure"
        },
        {
            "Feature": "activity_count",
            "Definition": "Total order transaction count during test observation window",
            "Data Source": "Transactions/order_test.csv",
            "Available?": "Yes",
            "Possible Fraud Signal": "High order volume in short window to exploit promos before detection"
        },
        {
            "Feature": "group_size",
            "Definition": "Total number of accounts in the connected graph component",
            "Data Source": "edge.csv (Disjoint Set Union / Connected Components)",
            "Available?": "Yes",
            "Possible Fraud Signal": "Large connected components or fragmented clusters <10"
        },
        {
            "Feature": "group_fraud_ratio",
            "Definition": "Percentage of labeled nodes in the connected component that are fraud",
            "Data Source": "node.csv label merged with edge.csv components",
            "Available?": "Yes",
            "Possible Fraud Signal": "Homophily signal: accounts linked to known fraudsters carry higher risk"
        },
        {
            "Feature": "group_density",
            "Definition": "Graph edge density within the connected component",
            "Data Source": "edge.csv (component edge count / max possible edges)",
            "Available?": "Yes",
            "Possible Fraud Signal": "Densely interconnected rings indicate coordinated bot farms"
        },
        {
            "Feature": "temporal_daily_concentration",
            "Definition": "Maximum single-day transaction fraction for the user",
            "Data Source": "Transactions/order_test.csv (order_time grouping)",
            "Available?": "Yes",
            "Possible Fraud Signal": "Synchronized activity spikes on specific promotion launch days"
        },
        {
            "Feature": "shared_r1_entity_count",
            "Definition": "Number of other accounts sharing the exact r1 entity hash",
            "Data Source": "Transactions/order_test.csv (r1 value matches)",
            "Available?": "Yes",
            "Possible Fraud Signal": "Shared payment token or bank account hash across multiple users"
        },
        {
            "Feature": "shared_r7_entity_count",
            "Definition": "Number of other accounts sharing the exact r7 entity hash",
            "Data Source": "Transactions/order_test.csv (r7 value matches)",
            "Available?": "Yes",
            "Possible Fraud Signal": "Shared physical delivery address or shipping endpoint hash"
        }
    ]
    return pd.DataFrame(features)

def calculate_exploratory_risk_score(user_row, w_degree=0.25, w_diversity=0.25, w_group_size=0.25, w_activity=0.25):
    """
    Computes a transparent, rule-based risk score (0 - 100) using configurable weights.
    """
    deg = user_row.get('degree', 0)
    div = user_row.get('relation_diversity', 0)
    g_size = user_row.get('group_size', 1)
    act = user_row.get('activity_count', 0)

    # Normalize metrics to 0 - 1 scale
    s_deg = min(1.0, deg / 20.0)
    s_div = min(1.0, div / 4.0)
    s_gsize = min(1.0, g_size / 30.0)
    s_act = min(1.0, act / 15.0)

    tot_weight = w_degree + w_diversity + w_group_size + w_activity + 1e-5
    norm_w_degree = w_degree / tot_weight
    norm_w_diversity = w_diversity / tot_weight
    norm_w_group_size = w_group_size / tot_weight
    norm_w_activity = w_activity / tot_weight

    score = (s_deg * norm_w_degree + 
             s_div * norm_w_diversity + 
             s_gsize * norm_w_group_size + 
             s_act * norm_w_activity) * 100.0

    contributing_factors = []
    if deg >= 10:
        contributing_factors.append(f"High node degree ({deg} connections)")
    if div >= 3:
        contributing_factors.append(f"High relation diversity ({div} shared relation types)")
    if g_size >= 15:
        contributing_factors.append(f"Large connected cluster ({g_size} accounts)")
    if act >= 10:
        contributing_factors.append(f"High transaction volume ({act} orders)")

    return round(score, 1), contributing_factors
