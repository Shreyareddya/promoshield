# Promo Abuse & Multi-Account Fraud Analytics Dashboard

An interactive, high-performance Streamlit analytics dashboard for exploring the **PromoGuardian / PPA Dataset**. Designed for cybersecurity and fraud analysts to perform exploratory data analysis, graph topology inspection, multi-account coordination pattern discovery, and candidate ML feature engineering across 3.27M users and 10M relational edges.

---

## 🚀 Key Features & Multi-Page Dashboard Architecture

1. **Page 1 — Executive Overview:** High-level dataset summary, ground-truth label breakdown, 8-relation edge distribution, and daily order activity.
2. **Page 2 — User / Account Analytics:** Account-level degree distributions, activity counts, relation diversity, and top connected users.
3. **Page 3 — Multi-Account / Coordination Analysis:** Connected components (Disjoint Set Union), group size distribution, and cluster density.
4. **Page 4 — Relation / Network Analysis:** Interactive 2D NetworkX/Plotly force-directed subgraph rendering with sample controls and user inspection side panel.
5. **Page 5 — Small / Fragmented Fraud Analysis:** Deep-dive investigation into small fraud clusters (<10 members) vs larger clusters to address PromoGuardian limitations.
6. **Page 6 — Temporal Analysis:** Time-series order volume, daily fraud trends, and activity burst/concentration flags.
7. **Page 7 — Fraud vs Normal Comparison:** Quantile tables, box plots, and density histograms comparing verified fraud (1) vs normal (0) accounts.
8. **Page 8 — Data Quality & Label Analysis:** Missing value heatmaps, label coverage breakdown, and explicit `Unknown ≠ Normal` warnings.
9. **Page 9 — Candidate Features for Our ML Model:** Feature engineering matrix strictly verified against dataset columns.
10. **Page 10 — Candidate Fraud-Risk Investigation:** Interactive rule-based risk calculator with customizable feature weight sliders.

---

## 🛠️ Performance & Optimization Strategy

- **Binary Parquet Caching:** Node degrees, disjoint-set connected components, relation degrees, and daily transaction volume are precalculated and stored as compact binary Parquet files in `promo_dashboard/data/`.
- **Sub-Second UI Loading:** Streamlit loads precomputed caches via `@st.cache_data` in under 100ms, eliminating redundant reads of the 1.14 GB ZIP archive.
- **Subgraph Sampling:** Interactive graph visualization caps node rendering (10 to 300 nodes) to maintain smooth, lag-free UI rendering on standard laptops.

---

## 💻 Installation & Usage

1. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Launch Dashboard:**
   ```bash
   streamlit run app.py
   ```
