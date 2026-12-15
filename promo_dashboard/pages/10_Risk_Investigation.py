import streamlit as st
import pandas as pd
import numpy as np
from src.visualization import apply_custom_css, render_kpi, COLOR_FRAUD, COLOR_NORMAL, COLOR_UNKNOWN
from src.data_loader import load_all_dataset_stats
from src.analytics import calculate_exploratory_risk_score

st.set_page_config(page_title="Risk Investigation | Promo Fraud Analytics", layout="wide")
apply_custom_css()

st.title("🔎 Page 10 — Candidate Fraud-Risk Investigation")
st.markdown("### Interactive Exploratory Heuristic Risk Calculator & Account Deep-Dive")

st.markdown("""
<div class="info-box">
ℹ️ <strong>Exploratory Scoring Protocol:</strong><br>
This interactive risk score is an <strong>exploratory rule-based heuristic</strong> designed for analyst investigation, 
NOT a final ML classifier. You can customize signal weights using the sliders on the left.
</div>
""", unsafe_allow_html=True)

user_df, group_df, temporal_df, edge_sample_df = load_all_dataset_stats()

# Sidebar Sliders for Weight Configuration
st.sidebar.header("⚙️ Feature Risk Weights")
w_degree = st.sidebar.slider("Node Degree Weight", 0.0, 1.0, 0.25, 0.05)
w_diversity = st.sidebar.slider("Relation Diversity Weight", 0.0, 1.0, 0.25, 0.05)
w_group_size = st.sidebar.slider("Group Size Weight", 0.0, 1.0, 0.25, 0.05)
w_activity = st.sidebar.slider("Activity Count Weight", 0.0, 1.0, 0.25, 0.05)

# Select User ID
target_user_id = st.number_input("Enter User ID to Investigate", min_value=0, max_value=len(user_df)-1, value=450)

user_match = user_df[user_df['id'] == target_user_id]

if not user_match.empty:
    u_row = user_match.iloc[0]
    score, factors = calculate_exploratory_risk_score(
        u_row,
        w_degree=w_degree,
        w_diversity=w_diversity,
        w_group_size=w_group_size,
        w_activity=w_activity
    )

    lbl_code = u_row['label']
    lbl_str = "Verified Fraud (1)" if lbl_code == 1 else ("Verified Normal (0)" if lbl_code == 0 else "Unknown (-1)")
    lbl_color = COLOR_FRAUD if lbl_code == 1 else (COLOR_NORMAL if lbl_code == 0 else COLOR_UNKNOWN)

    st.markdown("---")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_kpi("Exploratory Risk Score", f"{score} / 100", "Rule-Based Heuristic")
    with col2:
        render_kpi("Ground Truth Label", lbl_str, "Dataset Ground Truth")
    with col3:
        render_kpi("Node Degree", f"{u_row['degree']}", "Direct Connections")
    with col4:
        render_kpi("Group Size", f"{u_row['group_size']}", f"Group #{u_row['group_id']}")

    st.markdown("---")

    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("🚨 Risk Factor Explanation & Signals")
        st.markdown(f"#### **Potential Coordination Risk Assessment for User #{u_row['id']}**")
        
        st.markdown(f"- **Connected Accounts:** `{u_row['degree']}` direct relational links")
        st.markdown(f"- **Shared Relation Types:** `{u_row['relation_diversity']}` unique relation types active")
        st.markdown(f"- **Cluster Membership:** Part of connected component `{u_row['group_id']}` with `{u_row['group_size']}` total accounts")
        st.markdown(f"- **Group Fraud Ratio:** `{u_row['group_fraud_ratio']*100:.1f}%` of labeled accounts in group are fraud")
        st.markdown(f"- **Transaction Volume:** `{u_row['activity_count']}` orders during test period")

        if factors:
            st.markdown("##### **Key Contributing Risk Flags:**")
            for f in factors:
                st.markdown(f"  • ⚠️ {f}")
        else:
            st.info("No high-risk threshold triggers observed for this account under current weight settings.")

    with col_right:
        st.subheader("🔗 Relational Breakdown by Edge Type")
        st.markdown("**Edge Counts per Relation Type:**")
        rel_data = []
        for i in range(1, 9):
            cnt = u_row[f'r{i}_deg']
            rel_data.append({'Relation Type': f'r{i}_score', 'Connections': cnt})
        
        st.table(pd.DataFrame(rel_data))
