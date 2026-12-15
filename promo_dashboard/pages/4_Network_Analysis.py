import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from src.visualization import apply_custom_css, render_kpi, update_plotly_dark_theme, COLOR_FRAUD, COLOR_NORMAL, COLOR_UNKNOWN
from src.data_loader import load_all_dataset_stats, load_edge_sample
from src.graph_features import filter_subgraph_edges, build_plotly_network

st.set_page_config(page_title="Network Analysis | Promo Fraud Analytics", layout="wide")
apply_custom_css()

st.title("🕸️ Page 4 — Relation / Network Analysis")
st.markdown("### Interactive Subgraph Visualization & Multi-Account Topology Explorer")

user_df, group_df, temporal_df, edge_sample_df = load_all_dataset_stats()

# Controls Panel
col_ctrl1, col_ctrl2, col_ctrl3, col_ctrl4 = st.columns(4)
with col_ctrl1:
    rel_filter = st.selectbox("Relation Type Filter", ["All", "R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8"])
with col_ctrl2:
    min_deg = st.slider("Min Node Degree", 0, 50, 2)
with col_ctrl3:
    label_filter = st.selectbox("Label Focus", ["All", "Fraud", "Normal", "Unknown"])
with col_ctrl4:
    max_nodes = st.slider("Max Nodes to Render", 10, 300, 100)

# Main Graph & Side Panel Layout
col_graph, col_detail = st.columns([3, 1])

with col_graph:
    st.subheader("🌐 Relational Subgraph Rendering")
    
    sub_edges = filter_subgraph_edges(
        edge_sample_df,
        user_df,
        rel_filter=rel_filter,
        min_degree=min_deg,
        label_filter=label_filter,
        max_nodes=max_nodes
    )
    
    fig_net = build_plotly_network(sub_edges, user_df)
    st.plotly_chart(fig_net, use_container_width=True)

with col_detail:
    st.subheader("🔍 Node Inspector Panel")
    
    node_id_input = st.number_input("Enter User ID to Inspect", min_value=0, max_value=len(user_df)-1, value=450)
    
    user_match = user_df[user_df['id'] == node_id_input]
    if not user_match.empty:
        u_info = user_match.iloc[0]
        lbl_code = u_info['label']
        lbl_str = "Fraud" if lbl_code == 1 else ("Normal" if lbl_code == 0 else "Unknown")
        lbl_color = COLOR_FRAUD if lbl_code == 1 else (COLOR_NORMAL if lbl_code == 0 else COLOR_UNKNOWN)
        
        st.markdown(f"#### **User ID: {u_info['id']}**")
        st.markdown(f"**Ground Truth Label:** <span style='color:{lbl_color}; font-weight:bold;'>{lbl_str}</span>", unsafe_allow_html=True)
        st.markdown(f"**Total Degree:** {u_info['degree']} connections")
        st.markdown(f"**Relation Diversity:** {u_info['relation_diversity']} relation types")
        st.markdown(f"**Test Activity:** {u_info['activity_count']} orders")
        st.markdown(f"**Connected Component ID:** Group #{u_info['group_id']}")
        st.markdown(f"**Component Size:** {u_info['group_size']} accounts")
        st.markdown(f"**Group Fraud Ratio:** {u_info['group_fraud_ratio']*100:.1f}%")
        
        st.markdown("---")
        st.markdown("**Per-Relation Connections:**")
        for i in range(1, 9):
            deg_r = u_info[f'r{i}_deg']
            if deg_r > 0:
                st.text(f"  • r{i}_score: {deg_r} edges")
    else:
        st.warning("User ID not found.")
