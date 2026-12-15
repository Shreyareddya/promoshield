import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from src.visualization import apply_custom_css, render_kpi, update_plotly_dark_theme, COLOR_FRAUD, COLOR_NORMAL, COLOR_UNKNOWN
from src.data_loader import load_all_dataset_stats

st.set_page_config(page_title="User Analytics | Promo Fraud Analytics", layout="wide")
apply_custom_css()

st.title("👤 Page 2 — User / Account Analytics")
st.markdown("### Behavioral & Connectivity Analysis at the Individual User Account Level")

user_df, group_df, temporal_df, edge_sample_df = load_all_dataset_stats()

# Sidebar Filters
st.sidebar.header("🔍 User Filters")
label_choice = st.sidebar.selectbox("Filter by Label", ["All", "Fraud (1)", "Normal (0)", "Unknown (-1)"])
min_degree = st.sidebar.slider("Minimum Node Degree", 0, 100, 0)
min_activity = st.sidebar.slider("Minimum Activity Count", 0, 50, 0)

# Filter Dataset
filtered_df = user_df.copy()
if label_choice == "Fraud (1)":
    filtered_df = filtered_df[filtered_df['label'] == 1]
elif label_choice == "Normal (0)":
    filtered_df = filtered_df[filtered_df['label'] == 0]
elif label_choice == "Unknown (-1)":
    filtered_df = filtered_df[filtered_df['label'] == -1]

if min_degree > 0:
    filtered_df = filtered_df[filtered_df['degree'] >= min_degree]
if min_activity > 0:
    filtered_df = filtered_df[filtered_df['activity_count'] >= min_activity]

# Summary Metrics
c1, c2, c3, c4 = st.columns(4)
with c1:
    render_kpi("Selected Users", f"{len(filtered_df):,}", f"{len(filtered_df)/len(user_df)*100:.1f}% of Total")
with c2:
    render_kpi("Mean User Degree", f"{filtered_df['degree'].mean():.2f}", f"Max Degree: {filtered_df['degree'].max()}")
with c3:
    render_kpi("Mean Activity Count", f"{filtered_df['activity_count'].mean():.2f}", f"Max Orders: {filtered_df['activity_count'].max()}")
with c4:
    render_kpi("Mean Relation Diversity", f"{filtered_df['relation_diversity'].mean():.2f}", "Out of 8 Relation Types")

st.markdown("---")

# Chart Row 1: Distributions
col1, col2 = st.columns(2)

with col1:
    st.subheader("📈 Distribution of User Node Degree")
    fig_deg = px.histogram(
        filtered_df,
        x='degree',
        nbins=50,
        title="User Degree Distribution (Total Connected Accounts)",
        log_y=True,
        color_discrete_sequence=['#4FACFE']
    )
    st.plotly_chart(update_plotly_dark_theme(fig_deg), use_container_width=True)
    st.caption("ℹ️ **Explanation:** This histogram shows how many direct relationship connections each user has. The logarithmic scale highlights rare, ultra-dense hubs with over 100+ connected accounts.")

with col2:
    st.subheader("🛍️ Distribution of User Activity Count")
    fig_act = px.histogram(
        filtered_df,
        x='activity_count',
        nbins=50,
        title="User Activity Distribution (Transaction Order Count)",
        log_y=True,
        color_discrete_sequence=['#00E676']
    )
    st.plotly_chart(update_plotly_dark_theme(fig_act), use_container_width=True)
    st.caption("ℹ️ **Explanation:** Displays the frequency distribution of orders placed per user during the observation period. Most legitimate users place few orders, whereas high-volume spikes signal potential automated promo harvesting.")

st.markdown("---")

# Chart Row 2: Fraud vs Normal Comparative Distributions
st.subheader("⚔️ Fraud vs Normal Behavioral Distributions")

labeled_users = user_df[user_df['label'].isin([0, 1])].copy()
labeled_users['Label Name'] = labeled_users['label'].map({1: 'Fraud', 0: 'Normal'})

col3, col4 = st.columns(2)

with col3:
    fig_comp_deg = px.box(
        labeled_users,
        x='Label Name',
        y='degree',
        color='Label Name',
        color_discrete_map={'Fraud': COLOR_FRAUD, 'Normal': COLOR_NORMAL},
        title="User Degree: Fraud vs Normal (Log Scale)",
        log_y=True
    )
    st.plotly_chart(update_plotly_dark_theme(fig_comp_deg), use_container_width=True)
    st.caption("ℹ️ **Explanation:** Compares graph degree between verified fraud users and normal users. Fraud users exhibit systematically higher connectivity due to multi-account identity sharing.")

with col4:
    fig_comp_act = px.box(
        labeled_users,
        x='Label Name',
        y='activity_count',
        color='Label Name',
        color_discrete_map={'Fraud': COLOR_FRAUD, 'Normal': COLOR_NORMAL},
        title="Transaction Count: Fraud vs Normal (Log Scale)",
        log_y=True
    )
    st.plotly_chart(update_plotly_dark_theme(fig_comp_act), use_container_width=True)
    st.caption("ℹ️ **Explanation:** Compares total transaction orders. High activity combined with high degree is a key indicator of coordinated promo abuse.")

st.markdown("---")

# Top Highly Connected Users Table
st.subheader("🏆 Top Highly Connected Users")
top_connected = filtered_df.sort_values(by='degree', ascending=False).head(20)

display_cols = ['id', 'label', 'degree', 'relation_diversity', 'activity_count', 'group_size', 'group_fraud_ratio']
top_connected_display = top_connected[display_cols].copy()
top_connected_display['label_str'] = top_connected_display['label'].map({1: 'Fraud', 0: 'Normal', -1: 'Unknown'})

st.dataframe(top_connected_display, use_container_width=True)
