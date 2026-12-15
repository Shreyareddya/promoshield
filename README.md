# PromoShield

**Explainable Multi-Relational Graph Analytics, Stacking ML, and Critic-Verified Agentic AI for E-Commerce Promotion Abuse Detection**

PromoShield is an end-to-end promotion abuse detection and analyst investigation platform evaluated on the Public Promotion Abuse (PPA) benchmark (22,456,547 transactions, 3,267,961 user accounts, 10,012,449 multi-relational edges across relations $r_1$–$r_8$).

---

## Key Capabilities

1. **Vectorized Data & Graph Pipeline (`src/features/`, `src/graph/`)**
   - Memory-bounded DuckDB + Apache Parquet ingestion for 22.45M transactions and 14 per-user behavioral features.
   - Spatial-temporal context-scoped graph construction (`order_time`, `sku_id`, group size $\le 10$, IDF edge weighting) and Louvain modularity community partitioning.
   - Strictly leak-free 5-fold Out-of-Fold (OOF) and Leave-One-Out Bayesian-smoothed community target encoding (`OutOfFoldCommunityEncoder`), verified with label-flipping unit tests and a shuffled-label negative control.

2. **Hybrid GraphSAGE + Stacking Ensemble & Calibration (`src/models/`)**
   - 2-layer PyTorch Geometric GraphSAGE (`SAGEConv`, train-only feature normalization & `train_mask`-only labels) generating 32-dim embeddings.
   - 55-feature Stacking Ensemble (XGBoost, LightGBM, CatBoost + Logistic Regression meta-learner): **0.7262 Test PR-AUC** (5-seed mean **0.7377 ± 0.0116**), **0.8729 ROC-AUC** (5-seed **0.8795 ± 0.0064**), and **100.00% Precision@100** (5-seed **99.60% ± 0.55%**), retaining **0.7192 Test PR-AUC** on a forward chronological split (May 13–20 $\rightarrow$ May 20–28).
   - Exact **TreeSHAP** feature attributions, **Isotonic Regression** probability calibration (Test Brier `0.1303 -> 0.1015`), Bayes cost-optimal thresholding ($p^* = 0.0909$), and chunked batch scoring across 2,962,344 unlabeled accounts in 37.86s.

3. **Adaptive Critic-Verified LangGraph Investigation (`src/agents/`, `src/tools/`)**
   - Conditional Fast-Path vs. Deep-Graph routing (`route_after_behavior`) with Gemini 2.5 Flash narrative synthesis, SHA-256 disk caching, deterministic offline fallback, and a Critic reject-and-revise loop (`critic_verifier_node`) achieving **100.00% groundedness** across 100 blinded test cases.

4. **Drift Monitoring, REST/SSE API & Interactive Dashboards (`src/monitoring/`, `src/api/`, `frontend/`, `promo_dashboard/`)**
   - Population Stability Index (PSI), two-sample Kolmogorov-Smirnov (KS) tests, and streaming **River ADWIN** concept drift detection.
   - FastAPI backend with Server-Sent Events (SSE) streaming, persistent Human-in-the-Loop review queue, and audit logging.
   - **React 19 + TypeScript + Cytoscape.js** analyst console (`frontend/`) and a **10-page Streamlit EDA workbench** (`promo_dashboard/`).

---

## Project Structure

- `config/` — YAML configuration (`default_config.yaml`) and Pydantic settings (`src/config.py`)
- `src/features/` — Raw extraction, DuckDB behavioral aggregation, and OOF/LOO target encoding
- `src/graph/` — Graph bug audit, signal diagnosis, and context-scoped Louvain reconstruction
- `src/models/` — Baselines, GraphSAGE embeddings, Stacking Ensemble, TreeSHAP/Isotonic calibration, and batch inference
- `src/agents/` & `src/tools/` — Adaptive LangGraph state machine, Gemini client, and typed DuckDB/ML tools
- `src/monitoring/` — PSI, KS, and River ADWIN drift detector
- `src/eval/` — Chronological evaluation, graph baseline comparisons, label-bias ($r_4$) & small-group ablations, 5-seed rigor, cost sensitivity, API latency, and agent benchmarks
- `src/api/` — FastAPI REST + SSE server (`live_router.py`, `mock_router.py`, `runtime_store.py`)
- `frontend/` — React 19 + TypeScript + Tailwind + Cytoscape.js dashboard
- `promo_dashboard/` — 10-page Streamlit exploratory analytics dashboard
- `tests/` — Unit, API, adaptive routing, and Playwright E2E browser tests
- `reports/` — Benchmark CSVs/JSONs, IEEE paper (`IEEE_PROMOSHIELD_PAPER.tex` / `.md`), defense deck, and figures

---

## Setup & Running

1. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Dataset:** Download the Public Promotion Abuse (PPA) dataset archive (`rasje-osfstorage-archive.zip`) from the [PromoGuardian repository / OSF archive](https://github.com/0xllssFF/PromoGuardian) into the project root and run:
   ```bash
   python -m src.features.extract_data
   ```
3. **Run Backend API:**
   ```bash
   uvicorn src.api.main:app --host 0.0.0.0 --port 8000
   ```
4. **Run Frontend (development) or Docker Compose:**
   ```bash
   cd frontend && npm install && npm run dev
   # or from root:
   docker compose up --build
   ```
5. **Run Test Suite:**
   ```bash
   pytest -v
   ```
