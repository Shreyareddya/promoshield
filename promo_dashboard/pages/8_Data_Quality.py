import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from src.visualization import apply_custom_css, render_kpi, update_plotly_dark_theme, COLOR_FRAUD, COLOR_NORMAL, COLOR_UNKNOWN
from src.data_loader import load_all_dataset_stats

st.set_page_config(page_title="Data Quality & Labels | Promo Fraud Analytics", layout="wide")
apply_custom_css()

st.title("🛡️ Page 8 — Data Quality & Label Analysis")
st.markdown("### Ground-Truth Coverage, Missingness Audit & Label Integrity Analysis")

user_df, group_df, temporal_df, edge_sample_df = load_all_dataset_stats()

total_users = len(user_df)
fraud_cnt = (user_df['label'] == 1).sum()
normal_cnt = (user_df['label'] == 0).sum()
unknown_cnt = (user_df['label'] == -1).sum()
labeled_cnt = fraud_cnt + normal_cnt

c1, c2, c3, c4 = st.columns(4)
with c1:
    render_kpi("Total User Nodes", f"{total_users:,}", "100.0% Coverage")
with c2:
    render_kpi("Labeled Nodes", f"{labeled_cnt:,}", f"{labeled_cnt/total_users*100:.2f}% Label Coverage")
with c3:
    render_kpi("Unknown Nodes", f"{unknown_cnt:,}", f"{unknown_cnt/total_users*100:.2f}% Unlabeled")
with c4:
    render_kpi("Fraud/Normal Ratio", f"{fraud_cnt/normal_cnt:.2f}", f"Among {labeled_cnt:,} Labeled Users")

st.markdown("---")

st.markdown("""
<div class="danger-box">
🚨 <strong>UNKNOWN ≠ NORMAL WARNING:</strong><br>
In the PromoGuardian dataset, <strong>90.65% (2,962,344 users)</strong> are classified as Unknown (-1). 
Unknown users are unannotated nodes from the real-world platform where ground-truth labels could not be verified by platform operators. 
<strong>Do NOT treat Unknown nodes as legitimate negative samples in model training!</strong> Doing so introduces massive false negative noise into ML supervision.
</div>
""", unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    st.subheader("🎯 Label Distribution Breakdown")
    lbl_df = pd.DataFrame({
        'Label Status': ['Unknown (-1)', 'Normal (0)', 'Fraud (1)'],
        'Node Count': [unknown_cnt, normal_cnt, fraud_cnt],
        'Percentage': [unknown_cnt/total_users*100, normal_cnt/total_users*100, fraud_cnt/total_users*100]
    })
    
    fig_lbl = px.bar(
        lbl_df,
        x='Label Status',
        y='Node Count',
        text='Percentage',
        color='Label Status',
        color_discrete_map={'Unknown (-1)': COLOR_UNKNOWN, 'Normal (0)': COLOR_NORMAL, 'Fraud (1)': COLOR_FRAUD},
        title="Ground Truth Label Coverage"
    )
    fig_lbl.update_traces(texttemplate='%{text:.2f}%', textposition='outside')
    st.plotly_chart(update_plotly_dark_theme(fig_lbl), use_container_width=True)

with col2:
    st.subheader("📋 Transaction Log Relational Null Audit")
    null_audit = pd.DataFrame({
        'Relation Key': ['r1', 'r2', 'r3', 'r4', 'r5', 'r6', 'r7', 'r8'],
        'Presence in Transactions': ['99.3% Non-Null', '100% Null (Raw)', '100.0% Non-Null', '100% Null (Raw)', '100% Null (Raw)', '47.5% Non-Null', '100.0% Non-Null', '81.4% Non-Null'],
        'Processed Edge Representation': ['r1_score (5.5%)', 'r2_score (0.8%)', 'r3_score (0.04%)', 'r4_score (38.4%)', 'r5_score (0.9%)', 'r6_score (73.9%)', 'r7_score (8.5%)', 'r8_score (5.8%)']
    })
    st.table(null_audit)
    st.caption("ℹ️ **Note on Missing Transaction Keys:** Relations r2, r4, and r5 are 100% null in raw transaction logs because dataset authors directly compiled their graph link weights into `edge.csv` during test set filtering.")
