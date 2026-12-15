import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from src.visualization import apply_custom_css, render_kpi, update_plotly_dark_theme, COLOR_FRAUD, COLOR_NORMAL, COLOR_UNKNOWN
from src.data_loader import load_all_dataset_stats
from src.temporal_features import compute_activity_burstiness

st.set_page_config(page_title="Temporal Analysis | Promo Fraud Analytics", layout="wide")
apply_custom_css()

st.title("⏱️ Page 6 — Temporal Analysis")
st.markdown("### Time-Series Dynamics, Order Volatility & High Activity Concentration Days")

user_df, group_df, temporal_df, edge_sample_df = load_all_dataset_stats()

# Controls
st.sidebar.header("🗓️ Temporal Filters")
all_dates = sorted(temporal_df['order_time'].unique())
selected_dates = st.sidebar.multiselect("Select Order Dates", all_dates, default=all_dates)
selected_label = st.sidebar.selectbox("Filter Label", ["All", "Fraud", "Normal", "Unknown"])

# Filter temporal_df
filtered_temp = temporal_df[temporal_df['order_time'].isin(selected_dates)].copy()
if selected_label != "All":
    label_map = {"Fraud": 1, "Normal": 0, "Unknown": -1}
    filtered_temp = filtered_temp[filtered_temp['label'] == label_map[selected_label]]

# KPIs
tot_orders = filtered_temp['total_orders'].sum()
tot_users = filtered_temp['unique_users'].sum()

c1, c2, c3 = st.columns(3)
with c1:
    render_kpi("Selected Days Volume", f"{tot_orders:,}", "Total Transaction Orders")
with c2:
    render_kpi("Active Unique Users", f"{tot_users:,}", "Across Selected Filter")
with c3:
    render_kpi("Observation Span", f"{len(selected_dates)} Days", "Daily Resolution")

st.markdown("---")

col1, col2 = st.columns(2)

with col1:
    st.subheader("📈 Order Volume Trends Over Time")
    agg_time = filtered_temp.groupby('order_time')['total_orders'].sum().reset_index()
    fig_line = px.line(
        agg_time,
        x='order_time',
        y='total_orders',
        markers=True,
        title="Daily Order Activity Trend",
        color_discrete_sequence=['#4FACFE']
    )
    st.plotly_chart(update_plotly_dark_theme(fig_line), use_container_width=True)

with col2:
    st.subheader("⚡ Activity Burst & Concentration Detection")
    burst_df = compute_activity_burstiness(temporal_df)
    
    fig_burst = px.bar(
        burst_df,
        x='order_time',
        y='total_orders',
        color='concentration_flag',
        color_discrete_map={True: '#FF9F43', False: '#54A0FF'},
        title="Daily Transaction Volume with High Activity Concentration Flags",
        labels={'concentration_flag': 'High Concentration Burst (>1 Std)'}
    )
    st.plotly_chart(update_plotly_dark_theme(fig_burst), use_container_width=True)
    st.caption("ℹ️ **Analytical Note:** Days highlighted in orange exhibit **High Activity Concentration** (>1 standard deviation above mean). In promo abuse detection, temporal bursts indicate synchronized promo claiming spikes.")
