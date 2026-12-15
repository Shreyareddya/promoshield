import streamlit as st
import pandas as pd
from src.visualization import apply_custom_css
from src.analytics import get_candidate_feature_matrix

st.set_page_config(page_title="Feature Engineering | Promo Fraud Analytics", layout="wide")
apply_custom_css()

st.title("💡 Page 9 — Candidate Features for Our ML Model")
st.markdown("### Verified Feature-Engineering Taxonomy Derived Strictly from the Dataset")

st.markdown("""
<div class="info-box">
ℹ️ <strong>Feature Specification Protocol:</strong><br>
All candidate features listed below are constructed strictly using verified fields present in <code>node.csv</code>, <code>edge.csv</code>, and <code>Transactions/order_test.csv</code>. 
No hypothetical or non-existent metadata fields have been assumed.
</div>
""", unsafe_allow_html=True)

feat_df = get_candidate_feature_matrix()

st.subheader("📋 Machine Learning Feature Matrix")

# Display styled table
st.dataframe(
    feat_df,
    use_container_width=True,
    hide_index=True
)

st.markdown("---")

st.markdown("### 🧬 Feature Categorization Breakdown")

c1, c2, c3 = st.columns(3)
with c1:
    st.markdown("#### 1. Account-Level Features")
    st.markdown("""
    - `user_degree`: Total node connectivity
    - `activity_count`: Order volume in test window
    - `relation_diversity`: Count of active relation types (out of 8)
    """)

with c2:
    st.markdown("#### 2. Multi-Account & Graph Topology")
    st.markdown("""
    - `group_size`: Connected component account count
    - `group_fraud_ratio`: Fraction of fraud nodes in group
    - `group_density`: Structural edge density of cluster
    - `r6_degree`: Specific entity linkage degree
    """)

with c3:
    st.markdown("#### 3. Temporal & Entity Coordination")
    st.markdown("""
    - `temporal_daily_concentration`: Single-day max order fraction
    - `shared_r1_entity_count`: Payment/account co-occurrence
    - `shared_r7_entity_count`: Delivery address co-occurrence
    """)
