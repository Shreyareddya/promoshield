import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from src.visualization import apply_custom_css, render_kpi, update_plotly_dark_theme, COLOR_FRAUD, COLOR_NORMAL, COLOR_UNKNOWN
from src.data_loader import load_all_dataset_stats

st.set_page_config(page_title="Coordination Analysis | Promo Fraud Analytics", layout="wide")
apply_custom_css()

st.title("🤝 Page 3 — Multi-Account / Coordination Analysis")
st.markdown("### Investigating Coordinated Multi-Account Clusters & Group Density")

user_df, group_df, temporal_df, edge_sample_df = load_all_dataset_stats()

total_groups = len(group_df)
fraud_groups = group_df[group_df['is_fraud_group']].copy()
small_fraud_groups = fraud_groups[fraud_groups['group_size'] < 10]
large_fraud_groups = fraud_groups[fraud_groups['group_size'] >= 10]

# Key Group Metrics
c1, c2, c3, c4 = st.columns(4)
with c1:
    render_kpi("Total Connected Groups", f"{total_groups:,}", "Disjoint Components")
with c2:
    render_kpi("Groups with Fraud", f"{len(fraud_groups):,}", f"{len(fraud_groups)/total_groups*100:.2f}% of Groups")
with c3:
    render_kpi("Small Fraud Groups (<10)", f"{len(small_fraud_groups):,}", f"{len(small_fraud_groups)/len(fraud_groups)*100:.1f}% of Fraud Groups")
with c4:
    render_kpi("Large Fraud Groups (≥10)", f"{len(large_fraud_groups):,}", f"{len(large_fraud_groups)/len(fraud_groups)*100:.1f}% of Fraud Groups")

st.markdown("---")

st.markdown("""
<div class="info-box">
ℹ️ <strong>PromoGuardian Challenge Context:</strong> Traditional GNN models and graph algorithms often struggle to detect 
<strong>small and fragmented fraud groups (<10 accounts)</strong> because they lack dense structural signatures. 
Analyzing small cluster coordination is key to improving model sensitivity.
</div>
""", unsafe_allow_html=True)

# Group Size Category Distribution
col1, col2 = st.columns(2)

with col1:
    st.subheader("📊 Group Size Distribution (All Groups vs Fraud Groups)")
    
    # Categorize group sizes
    group_df['Size Category'] = pd.cut(
        group_df['group_size'],
        bins=[0, 1, 5, 10, 50, 10000],
        labels=['Single User (1)', 'Micro (2-5)', 'Small (6-9)', 'Medium (10-49)', 'Large (50+)']
    )
    
    size_summary = group_df.groupby(['Size Category', 'is_fraud_group']).size().unstack(fill_value=0).reset_index()
    size_summary.columns = ['Size Category', 'Normal/Unknown Groups', 'Fraud Groups']
    
    fig_size = px.bar(
        size_summary,
        x='Size Category',
        y=['Fraud Groups', 'Normal/Unknown Groups'],
        title="Group Size Categories (Count of Connected Components)",
        barmode='group',
        color_discrete_sequence=[COLOR_FRAUD, '#4FACFE']
    )
    st.plotly_chart(update_plotly_dark_theme(fig_size), use_container_width=True)

with col2:
    st.subheader("🎯 Fraud Ratio in Groups")
    fig_ratio = px.histogram(
        fraud_groups,
        x='fraud_ratio',
        nbins=20,
        title="Distribution of Fraud Ratio within Fraud-Containing Components",
        color_discrete_sequence=['#FF4B4B']
    )
    fig_ratio.update_layout(xaxis_title="Fraud Ratio (Fraud Nodes / Total Group Size)")
    st.plotly_chart(update_plotly_dark_theme(fig_ratio), use_container_width=True)

st.markdown("---")

# Fraud Group Deep Dive Table
st.subheader("🔬 Detected Fraud Groups Summary")

fraud_group_display = fraud_groups.sort_values(by='group_size', ascending=False).head(25)
display_cols = ['group_id', 'group_size', 'fraud_count', 'normal_count', 'unknown_count', 'fraud_ratio', 'avg_degree', 'total_activity']

st.dataframe(
    fraud_group_display[display_cols].rename(columns={
        'group_id': 'Group ID',
        'group_size': 'Group Size',
        'fraud_count': 'Fraud Users',
        'normal_count': 'Normal Users',
        'unknown_count': 'Unknown Users',
        'fraud_ratio': 'Fraud Ratio',
        'avg_degree': 'Avg Degree',
        'total_activity': 'Total Orders'
    }),
    use_container_width=True
)
