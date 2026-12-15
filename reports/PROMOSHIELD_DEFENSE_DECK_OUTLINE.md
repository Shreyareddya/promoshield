# PromoShield: 12-Slide Capstone & KSCST Defense Deck Outline

**Project:** PROMOSHIELD — An Explainable Multi-Relational Graph Analytics Framework for Promotion Abuse and Fraud Detection in E-Commerce  
**Team:** Shreya Reddy A (Leader), Kollareddy Lalith Subramanyaswara Reddy, Darshan E.S, Harish S.P  
**Guides:** Dr. Sridhar D & Dr. Oswalt Manoj S | Alliance University, Dept. of CSE

---

## Slide 1: Title & Team Overview
- **Visual:** Clean title banner + Alliance University / KSCST 50th Series badge.
- **Key Points:**
  - Project Title: *PromoShield: Multi-Relational Graph Analytics, Explainable Stacking ML, and Critic-Verified Agentic AI for E-Commerce Promotion Abuse*.
  - Team members, USNs, Faculty Guides, Theme 4 (FinTech, AI, Data Science).
- **Speaker Note:** Introduce PromoShield as a full-stack anti-abuse platform transforming 22.45M raw transactions into calibrated risk scores, interactive graph forensics, and critic-verified human review dossiers.

## Slide 2: Problem Statement & Why Account-Level Detection Fails
- **Visual:** Contrast diagram: Isolated puppet accounts (1–2 orders each) vs. Coordinated syndicate sharing stores/links/coupons.
- **Key Points:**
  - Promotion abuse drains marketing subsidies via multi-accounting farms ("puppet" accounts).
  - Industry context: Bureau 2026 study across 70M users uncovered 256 coordinated clusters (~45,000 accounts, 9,000 devices).
  - Empirical proof on PPA dataset: Fraud rate is flat (~21.05%–21.14%) across all order-volume deciles; Behavioral-only XGBoost gets **0.2124 Test PR-AUC** (vs. **0.2111** random chance).
- **Speaker Note:** Emphasize that fraudsters camouflage individual behavior; detection requires uncovering relational coordination.

## Slide 3: Dataset & Multi-Relational Graph Schema
- **Visual:** Relation table ($r_1$–$r_8$) + edge homophily bar chart.
- **Key Points:**
  - Public Promotion Abuse (PPA) benchmark (*PromoGuardian*, Li et al., `arXiv:2510.12652`): **22,456,547** transactions, **3,267,961** users, **10.01M** graph edges.
  - 305,617 labeled accounts (22.42% fraud) and **2,962,344** unlabeled accounts (90.65%).
  - Frozen modeling partition: 63,179 users (21.11% fraud), 70/15/15 split (44,225 / 9,477 / 9,477).
  - High fraud homophily on private platform relations: $r_4$ Retail Store (**84.00%**), $r_2$ Share Link (**81.05%**), $r_7$ Coupon (**80.06%**).

## Slide 4: Engineering Breakthrough — Resolving Bipartite Explosion
- **Visual:** Before/After graph comparison (giant spurious clique vs. context-scoped communities).
- **Key Points:**
  - Root-cause audit of early Colab prototype (`capstone.py`): unconstrained co-occurrence joins yielded **0.2282 Val PR-AUC** (random chance).
  - **90.56%** of $r_7$ coupon pairs bought different SKUs; **88.34%** bought on different days.
  - Fix: Spatial-temporal context scoping (same `order_time` + same `sku_id` + group size $\le 10$ + IDF edge weights) + pruning to 695,040 high-precision edges (**96.87% Louvain purity** on covered training nodes) + integrating `edge.csv` multi-relational topology (**199,500 communities**).

## Slide 5: Mathematical Rigor — Zero-Leakage Out-of-Fold Encoding
- **Visual:** Diagram of 5-Fold OOF quarantine vs. naive leaked encoding + Leakage Delta chart.
- **Key Points:**
  - Naive global community fraud rates leak test labels (+0.0225 XGBoost, +0.0683 LogReg PR-AUC inflation).
  - Strict 5-Fold OOF & LOO Bayesian smoothing ($\alpha = 10.0$) guarantees zero self-label contribution.
  - Verified by **4/4 unit tests** (`tests/test_leakage_safeguards.py`) and **Shuffled-Label Negative Control** (Val PR-AUC collapses to **0.2279**).

## Slide 6: System Architecture (5-Stage Pipeline)
- **Visual:** Embed [promoshield_system_architecture.png](file:///g:/My%20Drive/Capstone/reports/figures/promoshield_system_architecture.png).
- **Key Points:**
  - Stage 1: DuckDB + Parquet streaming ingestion (<4GB RAM, 22.45M rows).
  - Stage 2: Louvain communities + 2-layer PyTorch Geometric GraphSAGE (32-dim embeddings).
  - Stage 3: 55-feature store (14 behavioral + 8 graph/community + 1 OOF rate + 32 GNN embeddings).
  - Stage 4: Stacking Ensemble (XGBoost + LightGBM + CatBoost + Meta-Learner) + Isotonic Calibration + TreeSHAP.
  - Stage 5: Live FastAPI + React/Cytoscape HITL Review Queue + River ADWIN Drift Monitor.

## Slide 7: Empirical Results — Ablation, Like-for-Like Baselines & Multi-Seed Rigor
- **Visual:** Embed [promoshield_ablation_performance.png](file:///g:/My%20Drive/Capstone/reports/figures/promoshield_ablation_performance.png) + like-for-like table (`reports/like_for_like_table.csv`).
- **Key Points:**
  - **Behavioral Only (XGB):** `0.2108 ± 0.0031` PR-AUC (5 seeds).
  - **Graph Baselines on Our Split:** FRAUDAR-style peeling (`0.3583` PR-AUC, `0.3719` F1), 2-layer GraphSAGE (`0.4723` PR-AUC, `0.4711` F1@Val*), 2-layer GAT (`0.4624` PR-AUC, `0.4542` F1@Val*).
  - **Stacking Ensemble + GNN (55 feats):** **0.7262 Test PR-AUC** (5-seed mean **0.7377 ± 0.0116**), **0.8729 ROC-AUC** (5-seed **0.8795 ± 0.0064**), **0.6404 F1@Val***, **100.00% Precision@100** (5-seed **99.60% ± 0.55%**).
  - **Chronological Split (May 13–20 $\rightarrow$ May 20–28):** **0.7192 Test PR-AUC** (XGB) / **0.6420 F1** (`P=0.6250, R=0.6600` calibrated @ Val-F1*).
  - **Label-Bias Check (No-$r_4$ Retail Store):** Retains **0.6697 PR-AUC** (`0.8403` ROC-AUC, `97.00%` P@100, `92.42%` Louvain purity) and **80.20% recall** on small groups (`<10` members, full graph).
  - *Note vs. PromoGuardian (IEEE S&P 2026 Table 3):* Paper reports `P=0.9107, R=0.6992, F1=0.7911` on full 5.69M-user PPA (`1.68%` fraud + sampled unlabeled groups), whereas the OSF archive has 3.27M test-window users (`21.11%` modeling prevalence).

## Slide 8: Calibration, Cost-Optimal Thresholding & TreeSHAP Explainability
- **Visual:** Calibration Brier improvement + TreeSHAP top feature drivers chart.
- **Key Points:**
  - Isotonic Regression cuts test Brier score from **0.1303 $\rightarrow$ 0.1015** (-22.1% calibration error).
  - Cost-sensitive Bayes threshold ($C_{\text{FN}}=\$100, C_{\text{FP}}=\$10$): **$p^* = 0.0909$**; cost-ratio sweep (`2:1` to `20:1`) spans `$5,580` to `$320,720` simulated net savings.
  - Top TreeSHAP global drivers: `community_id_fraud_rate_oof` (1.2127), `degree` (0.2993), `gnn_emb_28` (0.2891), `community_size` (0.1925).

## Slide 9: Adaptive Critic-Verified Multi-Agent Investigation Architecture
- **Visual:** Embed [promoshield_multiagent_workflow.png](file:///g:/My Drive/Capstone/reports/figures/promoshield_multiagent_workflow.png).
- **Key Points:**
  - LangGraph orchestrates adaptive routing (Fast-Path skips deep subgraph extraction for low-risk `< 0.0909` accounts) + a Critic reject-and-revise loop before deterministic fallback.
  - Strict governance: Agents never modify ML scores or execute auto-bans; human analyst approval is mandatory.
  - Blinded benchmark ($N=100$ quarantined cases): **32/100 Fast-Path** (`3.44s/case` vs. `4.92s/case` Deep Graph), **100.00% pre-Critic & post-Critic groundedness**, **86.00% fraud recall**, **72.88% F1** (matching Score+SHAP `1.24s/case` with zero decision drift while adding verified dossiers & subgraphs).

## Slide 10: Phase 16 — Full-Graph Inductive Inference (2.96M Users) & Drift Monitoring
- **Visual:** Embed [promoshield_cost_sensitivity.png](file:///g:/My%20Drive/Capstone/reports/figures/promoshield_cost_sensitivity.png) & [promoshield_drift_monitoring.png](file:///g:/My%20Drive/Capstone/reports/figures/promoshield_drift_monitoring.png).
- **Key Points:**
  - Full-graph inductive GraphSAGE forward pass across **3,267,961** nodes and **20.02M** directed edges (`15.39s` CPU) eliminates zero-padded embeddings.
  - Scored all **2,962,344** unlabeled users in **39.67s** (41.7 MB Parquet; mean score `0.2274`).
  - Routing: **277,849** `RECOMMEND_RESTRICTION` (`13,208` `CRITICAL`, `264,641` `HIGH`), **1,838,591** `MANUAL_REVIEW`, **845,904** `AUTO_PASS` (`1,902,879` `LOW` tier).
  - Monitoring (`/monitoring/drift`): **18/22 features stable** (PSI < 0.10); real inductive embeddings cut `Score PSI` $9\times$ (`3.2119` $\rightarrow$ **0.3540**) with **4 River ADWIN alerts** (`delta=0.002`) on degree/velocity selection shift.

## Slide 11: Phase 17 — Full-Stack Live Demo, Latency & Deployment Readiness
- **Visual:** Live screenshots / walkthrough of React 19 + Cytoscape.js UI (`VITE_USE_MOCKS=false`).
- **Key Points:**
  - All 9 UI routes wired live to FastAPI: Overview, Model Evaluation, User Risk + TreeSHAP, Cytoscape Community Explorer, Triage Queue, SSE Agent Investigation Stream, Human Review Queue, Drift Monitor, Audit Log.
  - Interactive analyst triage latency (warm-cache `TestClient`): `223.0ms` (`p50`) scoring, `320.6ms`–`449.4ms` (`p50`) triage/graph/SHAP.
  - Containerized with `Dockerfile`, `frontend/Dockerfile` (Nginx SSE proxy), and `docker-compose.yml`.
  - **18/18 pytest tests passing** (leakage safeguards, graph rules, adaptive routing + Critic loop, live API, SSE streaming, drift, review queue, audit log, and **Playwright E2E browser workflow**).

## Slide 12: Limitations, Future Roadmap & Conclusion
- **Key Points:**
  - *Limitations:* The 2.96M unlabeled accounts carry no ground-truth labels (tier counts represent predictions, not verified fraud); partial reliance on $r_4$ retail-store clustering (though `0.6697` PR-AUC / `0.8403` ROC-AUC survives without $r_4$); interactive triage latency (`~223–449ms`) rather than sub-10ms inline checkout blocking; cost sweep is an assumed-cost simulation.
  - *Future Work:* Dynamic temporal graph networks (TGN), online ADWIN-triggered retraining, and running PromoGuardian's released TransR+autoencoder baseline head-to-head.
  - *Takeaway:* Verified end-to-end engineering from 22.45M raw transactions to IEEE double-column journal manuscript & containerized deployment.
