import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from src.visualization import apply_custom_css, render_kpi, update_plotly_dark_theme, COLOR_FRAUD, COLOR_NORMAL, COLOR_UNKNOWN
from src.data_loader import load_all_dataset_stats
from src.temporal_features import plot_daily_order_activity

st.set_page_config(page_title="Executive Overview | Promo Fraud Analytics", layout="wide")
apply_custom_css()

st.title("📊 Page 1 — Executive Overview")
st.markdown("### High-Level Summary of the PPA Graph & Transaction Dataset")

user_df, group_df, temporal_df, edge_sample_df = load_all_dataset_stats()

total_nodes = len(user_df)
total_edges = 10012449
fraud_users = (user_df['label'] == 1).sum()
normal_users = (user_df['label'] == 0).sum()
unknown_users = (user_df['label'] == -1).sum()
labeled_users = fraud_users + normal_users
fraud_pct_labeled = (fraud_users / labeled_users) * 100.0 if labeled_users > 0 else 0

# KPI Cards Row
c1, c2, c3, c4, c5 = st.columns(5)
with c1:
    render_kpi("Total Nodes / Users", f"{total_nodes:,}", "Full Dataset")
with c2:
    render_kpi("Total Edges", f"{total_edges:,}", "8 Relation Types")
with c3:
    render_kpi("Fraud Users", f"{fraud_users:,}", f"{fraud_users/total_nodes*100:.2f}% of Total")
with c4:
    render_kpi("Normal Users", f"{normal_users:,}", f"{normal_users/total_nodes*100:.2f}% of Total")
with c5:
    render_kpi("Fraud % (Labeled)", f"{fraud_pct_labeled:.2f}%", f"Among {labeled_users:,} Labeled")

c6, c7, c8 = st.columns(3)
with c6:
    render_kpi("Unknown Users", f"{unknown_users:,}", f"{unknown_users/total_nodes*100:.2f}% of Total")
with c7:
    render_kpi("Relation Types", "8", "r1_score to r8_score")
with c8:
    render_kpi("Dataset Time Span", "16 Days", "May 13 - May 28, 1000")

st.markdown("---")

st.markdown("""
<div class="warning-box">
⚠️ <strong>Critical Ground Truth Warning:</strong> 90.65% of the users in this dataset are <strong>Unknown (-1)</strong>. 
Unknown users are unannotated accounts, NOT confirmed legitimate users. Do NOT treat unknown users as negative/normal samples in ML pipelines.
</div>
""", unsafe_allow_html=True)

# Visualizations Row 1: Fraud Distribution & Relation Overview
col_left, col_right = st.columns(2)

with col_left:
    st.subheader("🍩 Fraud Distribution Population")
    label_counts = pd.DataFrame({
        'Population Category': ['Unknown (-1)', 'Normal (0)', 'Fraud (1)'],
        'User Count': [unknown_users, normal_users, fraud_users],
        'Color': [COLOR_UNKNOWN, COLOR_NORMAL, COLOR_FRAUD]
    })
    
    fig_donut = px.pie(
        label_counts, 
        values='User Count', 
        names='Population Category',
        color='Population Category',
        color_discrete_map={
            'Unknown (-1)': COLOR_UNKNOWN,
            'Normal (0)': COLOR_NORMAL,
            'Fraud (1)': COLOR_FRAUD
        },
        hole=0.4,
        title="User Population Breakdown (Unknown vs Normal vs Fraud)"
    )
    fig_donut.update_traces(textposition='inside', textinfo='percent+label+value')
    st.plotly_chart(update_plotly_dark_theme(fig_donut), use_container_width=True)

with col_right:
    st.subheader("🔗 Relational Edge Distribution")
    edge_type_data = pd.DataFrame({
        'Relation Type': ['r6_score', 'r4_score', 'r7_score', 'r8_score', 'r1_score', 'r5_score', 'r2_score', 'r3_score'],
        'Edge Count': [7404702, 3845316, 855891, 582558, 552601, 94055, 82254, 4246],
        'Percentage': [73.95, 38.41, 8.55, 5.82, 5.52, 0.94, 0.82, 0.04]
    })
    
    fig_bar = px.bar(
        edge_type_data,
        x='Relation Type',
        y='Edge Count',
        text='Percentage',
        color='Percentage',
        color_continuous_scale='Viridis',
        title="Number of Edges & Coverage % by Relation Type"
    )
    fig_bar.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
    st.plotly_chart(update_plotly_dark_theme(fig_bar), use_container_width=True)

st.markdown("---")

# Temporal Overview
st.subheader("📅 Temporal Overview & Order Volume")
fig_temp = plot_daily_order_activity(temporal_df)
st.plotly_chart(fig_temp, use_container_width=True)
