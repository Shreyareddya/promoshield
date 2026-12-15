import streamlit as st
import os
import sys

# Add root directory to path
sys.path.append(os.path.dirname(__file__))

from src.visualization import apply_custom_css, render_kpi
from src.data_loader import load_all_dataset_stats

st.set_page_config(
    page_title="Promo Fraud Analytics Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

apply_custom_css()

st.title("🛡️ Promo Abuse / Multi-Account Fraud Analytics Dashboard")
st.markdown("### Advanced Exploratory Data Analysis & Graph Topology Workbench")

st.markdown("""
<div class="info-box">
Welcome to the <strong>PromoGuardian / PPA Fraud Analytics Dashboard</strong>. 
This multi-page interactive application is designed for deep-dive exploratory data analysis, graph topology inspection, 
and multi-account coordination pattern discovery across <strong>3.27 million user nodes</strong> and <strong>10 million relational edges</strong>.
</div>
""", unsafe_allow_html=True)

# Load core dataset statistics
with st.spinner("Loading precalculated dataset metrics..."):
    user_df, group_df, temporal_df, edge_sample_df = load_all_dataset_stats()

total_users = len(user_df)
total_groups = len(group_df)
fraud_users = (user_df['label'] == 1).sum()
normal_users = (user_df['label'] == 0).sum()
unknown_users = (user_df['label'] == -1).sum()

col1, col2, col3, col4 = st.columns(4)
with col1:
    render_kpi("Total Graph Nodes", f"{total_users:,}", "Unique User Accounts")
with col2:
    render_kpi("Total Relational Edges", "10,012,449", "Across 8 Relation Types")
with col3:
    render_kpi("Verified Fraud Accounts", f"{fraud_users:,}", f"{fraud_users/(fraud_users+normal_users)*100:.1f}% of Labeled Users")
with col4:
    render_kpi("Connected Components", f"{total_groups:,}", "Multi-Account Clusters")

st.markdown("---")
st.subheader("📌 Dashboard Navigation")
st.markdown("""
Use the sidebar on the left to navigate through the 10 specialized analytical modules:

1. **Executive Overview:** High-level dataset summary, label split, edge distribution, and order volume.
2. **User / Account Analytics:** User-level degree, relation diversity, and activity distributions.
3. **Multi-Account / Coordination Analysis:** Connected component sizes, density, and group-level coordination.
4. **Relation / Network Analysis:** Interactive 2D graph visualization of subgraphs with custom filters.
5. **Small / Fragmented Fraud Analysis:** Specialized deep dive into fraud clusters with <10 members.
6. **Temporal Analysis:** Daily order trends, daily fraud patterns, and high activity concentration days.
7. **Fraud vs Normal Comparison:** Comparative statistical distributions between known fraud and normal users.
8. **Data Quality & Label Analysis:** Missing values, label coverage (90.65% Unknown), and data integrity warnings.
9. **Candidate Features for ML:** Verified feature engineering table derived from dataset metrics.
10. **Candidate Fraud-Risk Investigation:** Interactive rule-based risk calculator with customizable weights.
""")
