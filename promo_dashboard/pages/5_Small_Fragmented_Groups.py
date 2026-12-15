import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from src.visualization import apply_custom_css, render_kpi, update_plotly_dark_theme, COLOR_FRAUD, COLOR_NORMAL
from src.data_loader import load_all_dataset_stats

st.set_page_config(page_title="Small & Fragmented Groups | Promo Fraud Analytics", layout="wide")
apply_custom_css()

st.title("🧩 Page 5 — Small / Fragmented Fraud Analysis")
st.markdown("### Targeted Investigation of Fragmented Fraud Clusters (<10 Accounts)")

user_df, group_df, temporal_df, edge_sample_df = load_all_dataset_stats()

fraud_groups = group_df[group_df['is_fraud_group']].copy()
fraud_groups['Group Type'] = np.where(fraud_groups['group_size'] < 10, 'Small Fraud Group (<10)', 'Large Fraud Group (≥10)')

small_fg = fraud_groups[fraud_groups['group_size'] < 10]
large_fg = fraud_groups[fraud_groups['group_size'] >= 10]

# KPIs
c1, c2, c3, c4 = st.columns(4)
with c1:
    render_kpi("Small Fraud Groups (<10)", f"{len(small_fg):,}", f"{len(small_fg)/len(fraud_groups)*100:.1f}% of Fraud Groups")
with c2:
    render_kpi("Large Fraud Groups (≥10)", f"{len(large_fg):,}", f"{len(large_fg)/len(fraud_groups)*100:.1f}% of Fraud Groups")
with c3:
    render_kpi("Small Group Avg Degree", f"{small_fg['avg_degree'].mean():.2f}", f"Large Group: {large_fg['avg_degree'].mean():.2f}")
with c4:
    render_kpi("Small Group Avg Orders", f"{small_fg['avg_activity'].mean():.2f}", f"Large Group: {large_fg['avg_activity'].mean():.2f}")

st.markdown("---")

col1, col2 = st.columns(2)

with col1:
    st.subheader("📌 Scatter: Group Size vs Average Node Degree")
    fig_scat1 = px.scatter(
        fraud_groups,
        x='group_size',
        y='avg_degree',
        color='Group Type',
        size='fraud_count',
        color_discrete_map={'Small Fraud Group (<10)': '#FF9F43', 'Large Fraud Group (≥10)': COLOR_FRAUD},
        title="Group Size vs Average Degree (Fraud Groups)",
        log_x=True,
        log_y=True,
        hover_data=['group_id', 'group_size', 'fraud_count']
    )
    st.plotly_chart(update_plotly_dark_theme(fig_scat1), use_container_width=True)

with col2:
    st.subheader("🛍️ Scatter: Group Size vs Average Activity (Orders)")
    fig_scat2 = px.scatter(
        fraud_groups,
        x='group_size',
        y='avg_activity',
        color='Group Type',
        size='fraud_count',
        color_discrete_map={'Small Fraud Group (<10)': '#FF9F43', 'Large Fraud Group (≥10)': COLOR_FRAUD},
        title="Group Size vs Average Activity per Member",
        log_x=True,
        log_y=True,
        hover_data=['group_id', 'group_size', 'total_activity']
    )
    st.plotly_chart(update_plotly_dark_theme(fig_scat2), use_container_width=True)

st.markdown("---")

# Box plots comparison
st.subheader("📊 Metric Distributions: Small vs Large Fraud Groups")
col3, col4 = st.columns(2)

with col3:
    fig_box_deg = px.box(
        fraud_groups,
        x='Group Type',
        y='avg_degree',
        color='Group Type',
        color_discrete_map={'Small Fraud Group (<10)': '#FF9F43', 'Large Fraud Group (≥10)': COLOR_FRAUD},
        title="Average Degree Comparison (Small vs Large Groups)"
    )
    st.plotly_chart(update_plotly_dark_theme(fig_box_deg), use_container_width=True)

with col4:
    fig_box_act = px.box(
        fraud_groups,
        x='Group Type',
        y='avg_activity',
        color='Group Type',
        color_discrete_map={'Small Fraud Group (<10)': '#FF9F43', 'Large Fraud Group (≥10)': COLOR_FRAUD},
        title="Average Activity Orders Comparison"
    )
    st.plotly_chart(update_plotly_dark_theme(fig_box_act), use_container_width=True)
