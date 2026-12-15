import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from src.visualization import apply_custom_css, render_kpi, update_plotly_dark_theme, COLOR_FRAUD, COLOR_NORMAL
from src.data_loader import load_all_dataset_stats

st.set_page_config(page_title="Fraud vs Normal Comparison | Promo Fraud Analytics", layout="wide")
apply_custom_css()

st.title("⚖️ Page 7 — Fraud vs Normal Side-by-Side Comparison")
st.markdown("### Comparative Statistical Distributions Across Verified Class Labels")

st.markdown("""
<div class="warning-box">
⚠️ <strong>Analytical Disclaimer:</strong> Observed statistical differences or correlations between Fraud (1) and Normal (0) accounts 
do <strong>NOT</strong> imply causation. Features identified here represent exploratory candidate signals for model evaluation.
Unknown (-1) users are excluded from this direct comparative view to prevent label ambiguity.
</div>
""", unsafe_allow_html=True)

user_df, group_df, temporal_df, edge_sample_df = load_all_dataset_stats()

# Filter labeled accounts only
labeled_df = user_df[user_df['label'].isin([0, 1])].copy()
labeled_df['Label Name'] = labeled_df['label'].map({1: 'Fraud (1)', 0: 'Normal (0)'})

fraud_set = labeled_df[labeled_df['label'] == 1]
normal_set = labeled_df[labeled_df['label'] == 0]

st.subheader("📊 Quantile & Summary Statistics Table")

selected_feature = st.selectbox(
    "Select Feature to Compare",
    ['degree', 'activity_count', 'relation_diversity', 'group_size', 'r6_deg', 'r4_deg']
)

def get_stats_summary(series, name):
    return {
        'Population': name,
        'Count': len(series),
        'Mean': round(series.mean(), 2),
        'Std Dev': round(series.std(), 2),
        'Median (P50)': round(series.median(), 2),
        '25th Pct': round(series.quantile(0.25), 2),
        '75th Pct': round(series.quantile(0.75), 2),
        '95th Pct': round(series.quantile(0.95), 2),
        'Max': round(series.max(), 2)
    }

stats_list = [
    get_stats_summary(fraud_set[selected_feature], "Fraud (1)"),
    get_stats_summary(normal_set[selected_feature], "Normal (0)")
]
st.table(pd.DataFrame(stats_list))

st.markdown("---")

col1, col2 = st.columns(2)

with col1:
    st.subheader(f"📦 Boxplot Distribution: {selected_feature}")
    fig_box = px.box(
        labeled_df,
        x='Label Name',
        y=selected_feature,
        color='Label Name',
        color_discrete_map={'Fraud (1)': COLOR_FRAUD, 'Normal (0)': COLOR_NORMAL},
        title=f"{selected_feature} Boxplot (Log Scale)",
        log_y=True
    )
    st.plotly_chart(update_plotly_dark_theme(fig_box), use_container_width=True)

with col2:
    st.subheader(f"📈 Histogram Density: {selected_feature}")
    fig_hist = px.histogram(
        labeled_df,
        x=selected_feature,
        color='Label Name',
        barmode='overlay',
        color_discrete_map={'Fraud (1)': COLOR_FRAUD, 'Normal (0)': COLOR_NORMAL},
        title=f"Overlay Histogram for {selected_feature}",
        log_y=True
    )
    st.plotly_chart(update_plotly_dark_theme(fig_hist), use_container_width=True)
