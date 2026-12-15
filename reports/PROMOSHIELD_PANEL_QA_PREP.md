# PromoShield: Panel & KSCST Defense Q&A Preparation

*All numerical claims below are strictly anchored to verified artifacts in `reports/` and `data/processed/`.*

---

### Q1. Why did your initial Colab prototype get ~0.22 PR-AUC, and how did you fix it?
**Answer:**  
In `capstone.py`, edges were constructed by joining users solely on `relation_value` across the entire 8-day window without matching `sku_id` or `order_time`. Our Phase 9 audit proved that for coupon relation $r_7$, **90.56%** of linked user pairs bought different products and **88.34%** transacted on different days (and 99.62% / 98.11% for $r_6$). That created giant false cliques connecting unrelated shoppers. We resolved this in two ways: (1) adding spatial-temporal context scoping (`order_time` + `sku_id` + group size $\le 10$ + IDF weighting), which achieved **96.87% Louvain community purity** on covered training nodes; and (2) incorporating the full multi-relational `edge.csv` graph—specifically private platform linkages $r_4$ (Retail Store, **84.00%** fraud homophily) and $r_2$ (Share Link, **81.05%** fraud homophily)—which lifted Stacking+GNN Test PR-AUC to **0.7266** and **100.00% Precision@100**.

---

### Q2. Why do purely behavioral features fail completely (0.2124 PR-AUC vs. 0.2111 chance)?
**Answer:**  
Promotion abuse rings intentionally mimic normal consumer velocity by distributing orders across hundreds of puppet accounts (often 1–3 orders per account). Across order-volume deciles in the PPA dataset, the fraud rate stays flat at **21.05%–21.14%**. Single-account behavioral features (`transaction_count`, `unique_skus`, `active_days`) therefore contain virtually zero discriminative signal (**0.5056 Test ROC-AUC** for XGBoost). Only multi-relational structural topology exposes the underlying coordination.

---

### Q3. How do you guarantee there is no target leakage from Louvain community fraud rates?
**Answer:**  
Two safeguards enforce zero leakage:
1. **Unsupervised Graph Partitioning:** Louvain modularity runs purely on structural edges with zero access to labels $y$.
2. **Strict 5-Fold Out-of-Fold (OOF) Bayesian Smoothing:** In `src/features/target_encoding.py`, each training fold's `community_id_fraud_rate_oof` is computed exclusively from the other 4 folds with smoothing $\alpha = 10.0$, while validation/test/unlabeled users only read aggregate training-set rates. Four unit tests (`tests/test_leakage_safeguards.py`) prove mathematically zero change when flipping a node's own label, and our **Shuffled-Label Negative Control** collapses Val PR-AUC to **0.2279** (chance). We also quantified the naive leakage inflation (+0.0225 on XGBoost, +0.0683 on Logistic Regression).

---

### Q4. Did you evaluate temporal generalization, or only random splits?
**Answer:**  
Both. Beyond the frozen 70/15/15 stratified split (Test PR-AUC **0.7266** for Stacking+GNN, **0.7217** for XGBoost), we executed a strict chronological out-of-time evaluation (`reports/chronological_evaluation_results.csv`), training on May 13–20 and testing on May 20–28. Combined PromoShield XGBoost achieved **0.7192 Test PR-AUC**, **0.8677 Test ROC-AUC**, and **97.00% Precision@100**—a negligible delta of **-0.0025** compared to the stratified split.

---

### Q5. Why is Precision@100 = 100.00% and PR-AUC prioritized over raw accuracy?
**Answer:**  
With 21.11% fraud prevalence (78.89% normal), raw accuracy can be misleading. Fraud investigation teams have finite analyst bandwidth and inspect top-ranked queues first. PR-AUC measures precision-recall trade-offs specifically on the minority fraud class, and **Precision@100 = 100.00%** (**Precision@500 = 93.80%**) on the Stacking+GNN ensemble proves that analysts reviewing the highest-priority alerts encounter zero false positives in the top 100 accounts.

---

### Q6. Why use Isotonic Calibration and the specific threshold $p^* = 0.0909$?
**Answer:**  
Tree ensembles trained with `scale_pos_weight` output uncalibrated margin scores rather than true probabilities. Fitting Isotonic Regression on the held-out validation set lowered the test Brier score by **22.3%** (**0.1307 $\rightarrow$ 0.1016**). Using classical Bayesian decision theory with an illustrative 10:1 cost asymmetry (missed fraud loss $C_{\text{FN}} = \$100$ vs. manual review audit cost $C_{\text{FP}} = \$10$), the optimal alert threshold is $p^* = \frac{10}{100 + 10} = 0.0909$.

---

### Q7. How did you handle ~2.96M unlabeled users in Phase 16, and what did River ADWIN detect?
**Answer:**  
Using a full-graph inductive GraphSAGE forward pass across all **3,267,961** nodes and **20,024,898** directed edges (**15.39s** on CPU), we generated real 32-dim embeddings for every unlabeled account (eliminating zero-padding). We then joined all **2,962,344** unlabeled users (`label = -1`) via DuckDB chunked streaming (`src/models/batch_inference.py`), mapped community priors strictly from the 70% training split, and scored every account in **39.67 seconds** (`data/processed/unlabeled_predictions.parquet`, 41.7 MB, `mean_calibrated_score = 0.2274`, `AUTO_PASS = 845,904`). Note that unlabeled tier counts (`13,208` `CRITICAL`, `264,641` `HIGH`, `781,616` `MEDIUM`, `1,902,879` `LOW`) represent model predictions rather than verified labels.  
In drift monitoring (`src/monitoring/drift_detector.py`), **18 of 22 features** stayed stable ($\text{PSI} < 0.10$, e.g., `transaction_count` PSI = 0.0085), while 4 graph topology features (`community_size` PSI = 0.5183, `degree` PSI = 0.4177, `r6_degree` PSI = 0.2804) triggered **4 River ADWIN alerts** (`delta=0.002`) due to the labeled-vs-unlabeled degree selection shift (10.48 vs. 5.58). Replacing zero-padded embeddings with real inductive embeddings cut `Score PSI` by $9\times$ (from `3.2119` down to **0.3540**).

---

### Q8. How do you prevent LLM hallucinations in the Agentic AI investigation tier?
**Answer:**  
Three guardrails enforce strict factual grounding:
1. **Read-Only Tool Architecture:** Agents cannot query raw unverified tables freely, invent edges, modify ML scores, or ban accounts—they only invoke typed FastAPI/DuckDB tools (`get_fraud_score`, `get_user_profile`, `get_community_report`, `get_user_explanation`).
2. **Independent Critic Verifier:** Every synthesized dossier passes through `critic_verifier_node` to audit numeric citations against raw tool outputs, achieving **100.00% factual groundedness** across 100 blinded cases (`reports/agent_evaluation_benchmark_100_cases.csv`).
3. **Mandatory Human-in-the-Loop (HITL):** Agents only emit recommendations (`LIMIT_PROMO`, `MANUAL_REVIEW`); binding enforcement requires explicit analyst approval in `/review-queue`.

---

### Q9. What did the 100-case blinded agent benchmark achieve with live Gemini 2.5 Flash?
**Answer:**  
Earlier pre-Phase-16 runs used offline fallback and lacked train-only OOF community lookup in `feature_tools.py`, yielding only 6.00% recall. After wiring strict train-only OOF encoding (`OutOfFoldCommunityEncoder`) into `src/tools/feature_tools.py` and upgrading our 5-assertion Critic verifier (`src/agents/investigation_graph.py`), re-running `src/eval/agent_eval.py` ($N=100$: 50 fraud, 50 normal, strictly quarantined test labels) with live **Gemini 2.5 Flash** (`reports/agent_evaluation_summary.json`) achieved **86.00% fraud recall** (43/50 caught), **66.15% precision** at $p^* = 0.0909$, **74.78% F1-score**, **71.00% decision accuracy**, and **100.00% factual groundedness** across all 100 cases.

---

### Q10. How does your system compare to the base paper (*PromoGuardian*, IEEE S&P 2026)?
**Answer:**  
*PromoGuardian* (Li et al., 2026 IEEE S&P, pp. 3873–3890) introduces TransR multi-relation knowledge graph fusion + attention aggregation + semi-supervised autoencoder, reporting **Precision 0.9107, Recall 0.6992, F1 0.7911, Accuracy 0.9923** on the full PPA evaluation (Table 3, 1.68% fraud rate + sampled unlabeled groups) and **0.9315** precision in 7-day Meituan deployment (Table 5). Note that our OSF public release contains **3,267,961 users** and **10,012,449 fused edges** (filtered to test-window users vs. 5,693,351 total / ~29.98M per-relation edges in Paper Table 1) with a **21.11%–22.42% labeled fraud prevalence**, so raw metrics are not directly on identical label distributions. To establish a fair like-for-like comparison on our split (`reports/like_for_like_table.csv`), we benchmarked:
- **FRAUDAR-Style Dense Peeling:** 0.3583 PR-AUC, 0.6297 ROC-AUC, 0.3719 F1, 67.00% P@100
- **GraphSAGE (PyG 2-Layer, Train-Norm):** 0.4723 PR-AUC, 0.7512 ROC-AUC, 0.4711 F1@Val*, 91.00% P@100
- **GAT (PyG 2-Layer Multi-Head, Train-Norm):** 0.4624 PR-AUC, 0.7373 ROC-AUC, 0.4542 F1@Val*, 86.00% P@100
- **PromoShield Stacking+GNN (55 feats):** **0.7262 PR-AUC** (5-seed mean **0.7377 ± 0.0116**), **0.8729 ROC-AUC** (5-seed **0.8795 ± 0.0064**), **0.6404 F1@Val***, and **100.00% P@100** (5-seed **99.60% ± 0.55%**)
- **PromoShield Chronological OOT (Calibrated XGB @ Val-F1*):** **0.7039 PR-AUC**, **0.8666 ROC-AUC**, **0.6420 F1** (`P=0.6250, R=0.6600`), **97.00% P@100**

PromoGuardian explicitly initializes node features as uniform $\mathbf{1}$ vectors and lists discriminative node-feature fusion and scalability/robustness quantification as open challenges (Section 8 & Appendix A.4). PromoShield directly addresses those gaps with 55-feature fusion, DuckDB 4GB-bounded scaling (2.96M users in 37.86s), strict OOF leakage guarantees, Isotonic calibration, TreeSHAP, River ADWIN drift detection, and Critic-verified LangGraph investigations.

---

### Q11. Could Retail Store ($r_4$) heuristic normal sampling cause label-construction bias?
**Answer:**  
We tested this directly in `reports/label_bias_and_graph_ablations.json`. In *PromoGuardian* Section 4.2, heuristic normal users were sampled in blocks of up to 100 users from 1,000 clean retail-store headers ($r_4$). Removing $r_4$ completely from `edge.csv` and recomputing degrees and Louvain communities drops Test PR-AUC from **0.7814** to **0.6697** (**ROC-AUC 0.8403**, **97.00% Precision@100**), while Louvain purity remains **92.42%** (vs. 92.09% with $r_4$). Even with $r_4$ and all community priors removed (`Behavior + No-r4 Degrees Only`), XGBoost achieves **0.4371 PR-AUC** / **0.7212 ROC-AUC** (2x chance). Furthermore, on small groups (<10 members—where *PromoGuardian* reports 85% of its false negatives occur), PromoShield achieves **80.20% recall** (`0.9206` ROC-AUC) with the full graph and **56.11% recall** (`0.8392` ROC-AUC) without $r_4$.

---

### Q12. What are the adaptive routing, cost-sensitivity, and API latency metrics?
**Answer:**  
1. **Adaptive LangGraph & Agent Ablation (`reports/agent_evaluation_summary.json`):** Low-risk cases (`< 0.0909`) take a Fast-Path skipping deep subgraph extraction (**32/100 cases**, cutting mean latency from **4.92s $\rightarrow$ 3.44s**), and the Critic verifier supports a reject-and-revise loop before fallback. Both `raw_groundedness` (pre-Critic) and post-Critic `groundedness` scored **100.00%** across 100 blinded cases (`86.00%` recall, `72.88%` F1 vs. `1.24s/case` for raw Score+SHAP without dossier/subgraph/audit).
2. **Cost-Ratio Sensitivity (`reports/like_for_like_and_rigor.json`):** Sweeping $C_{\text{FN}}:C_{\text{FP}}$ from `2:1` ($p^*=0.3333$, F1 `0.6455`, simulated net savings `$5,580`) to `10:1` ($p^*=0.0909$, Recall `93.65%`, `$129,710`) to `20:1` ($p^*=0.0476$, Recall `97.10%`, `$320,720`).
3. **Interactive API Latency:** Warm-cache FastAPI `TestClient` latency is sub-second for analyst triage (`GET /users/{id}/score` `p50=223.0ms`, `GET /communities/{id}/graph` `p50=328.9ms`, `GET /triage` `p50=320.6ms`, `GET /users/{id}/explanation` `p50=449.4ms`)—explicitly framed as interactive analyst triage rather than sub-10ms checkout blocking.

---

### Q13. Can PromoShield handle cold-start users or unseen communities at inference time?
**Answer:**  
Yes. Unseen communities smoothly fall back to the Bayesian training prior ($\bar{y}_{\text{train}} = 0.2111$), and isolated zero-degree accounts are scored via behavioral velocity and degree features without crashing. Long-term, inductive GraphSAGE neighbor sampling (`NeighborLoader`) can compute real-time embeddings for newly arriving nodes using only their 2-hop neighborhood.

---

### Q14. How is the system deployed and tested end-to-end?
**Answer:**  
The backend runs on FastAPI (`uvicorn`) backed by DuckDB and Apache Parquet, serving real-time SSE agent investigation streams (`/investigate/{case_id}/stream`), Cytoscape subgraphs (`/communities/{id}/graph`), TreeSHAP attributions, River ADWIN drift metrics (`/monitoring/drift`), and persistent HITL review & audit logs. The React 19 + TypeScript frontend (`VITE_USE_MOCKS=false`) is pre-built in `frontend/dist`, containerized via `Dockerfile` + `docker-compose.yml`, and passes **16/16 pytest tests** including a full **Playwright E2E browser test** (`tests/test_e2e_playwright.py`) across Triage, SSE Investigation, Cytoscape, Human Review, Drift, and Audit Log.
