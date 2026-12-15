# PromoShield: An Explainable Multi-Relational Graph Analytics and Critic-Verified Agentic AI Framework for Promotion Abuse Detection

**Shreya Reddy A\*, Kollareddy Lalith Subramanyaswara Reddy\*, Darshan E.S\*, Harish S.P\*, Sridhar D\*, Oswalt Manoj S\***  
*\*Department of Computer Science & Engineering, Alliance University, Bengaluru, Karnataka – 562106, India*  
*\{2023BCSE07AED209, 2023BCSE07AED121, 2023BCSE07AED075, 2023BCSE07AED098\}@alliance.edu.in*

---

## Abstract

Coordinated promotion abuse syndicates exploit e-commerce welcome vouchers, referral bounties, and flash-sale subsidies by distributing purchases across thousands of low-velocity "puppet" accounts. Evaluated in isolation, individual puppet accounts closely mimic genuine shoppers, causing purely tabular behavioral detectors to collapse to random chance. We present **PromoShield**, an end-to-end multi-relational graph analytics, stacking ensemble, and critic-verified agentic investigation framework evaluated on the Public Promotion Abuse (PPA) benchmark (22,456,547 transactions; 3,267,961 users; 8 relational modalities $r_1$–$r_8$). First, we diagnose and eliminate a pervasive bipartite graph explosion bug in unconstrained co-occurrence joins—where 90.56% of coupon-linked pairs spanned unrelated products—by enforcing spatial-temporal context scoping and leveraging multi-relational edges ($r_2$ share links, $r_4$ retail stores, $r_7$ coupons). Second, we introduce a strictly leak-free 5-fold Out-of-Fold (OOF) community target encoder alongside an inductive 2-layer GraphSAGE network (32-dimensional embeddings) and a stacking ensemble (XGBoost, LightGBM, CatBoost, Logistic Regression meta-learner). Across five stratified 70/15/15 seeds ($N=63,179$, 21.11% fraud prevalence, chance PR-AUC = 0.2111), behavioral features alone achieve 0.2108 $\pm$ 0.0031 Test PR-AUC, whereas PromoShield achieves **0.7377 $\pm$ 0.0116 Test PR-AUC** (+250% lift), **0.8795 $\pm$ 0.0064 Test ROC-AUC**, and **99.60% $\pm$ 0.55% Precision@100**, while maintaining **0.7192 Test PR-AUC** on a held-out chronological split (May 13–20 $\rightarrow$ May 20–28). Isotonic calibration reduces Brier loss by 22.1% (0.1303 $\rightarrow$ 0.1015) and supports simulated cost-ratio thresholding ($p^* = 0.0909$ at 10:1). Finally, we pair TreeSHAP explanations with an adaptive LangGraph multi-agent pipeline audited by a Critic verifier (100.00% groundedness across 100 blinded cases), execute a full-graph inductive GraphSAGE forward pass and batch scoring across all 2,962,344 unlabeled accounts in 39.67 seconds, and monitor post-deployment covariate shift via PSI/KS and River ADWIN.

**Keywords—** *Promotion Abuse Detection, Multi-Relational Graph Neural Networks, GraphSAGE, Louvain Community Detection, Target Leakage Mitigation, TreeSHAP, Agentic AI, Concept Drift Monitoring.*

---

## I. Introduction

Digital commerce platforms deploy promotional incentives—new-user welcome discounts, referral bounties, group-buying rebates, and targeted coupons—to drive customer acquisition. Organized fraud rings systematically harvest these incentives by operating farms of "puppet" accounts through emulators, SIM boxes, shared pickup hubs, and coordinated referral chains [1]. Unlike high-velocity credit card fraud, promotion abuse syndicates intentionally throttle per-account transaction volume so that each account places only a handful of ordinary-looking orders.

Empirical analysis on the Public Promotion Abuse (PPA) dataset [1] confirms this camouflage: across deciles of order volume (1–2 orders vs. 15+ orders), fraud prevalence remains virtually constant around 21.05%–21.14%. Consequently, conventional account-level tabular classifiers cannot separate coordinated abusers from legitimate consumers.

However, coordinating hundreds of puppet accounts leaves structural footprints across shared operational resources: delivery locations ($r_1$), invitation share links ($r_2$), delivery identities ($r_3$), physical merchant pickup points ($r_4$), group-buying teams ($r_5$), promotion campaigns ($r_6$), coupon codes ($r_7$), and incentive stimulations ($r_8$). Modeling these interactions as a multi-relational graph enables collective syndicate detection—provided two major engineering pitfalls are avoided:
1. **Unconstrained Bipartite Graph Explosion:** Naively linking users who share a public coupon or promotion across an entire catalog merges millions of unrelated shoppers into giant false cliques.
2. **Community Target Leakage:** Computing community fraud priors across all labeled nodes prior to train/test splitting leaks test labels directly into input features, artificially inflating offline metrics.

Furthermore, operational fraud teams require transparent, auditable rationales rather than opaque risk probabilities, and strictly prohibit fully automated account bans due to false-positive customer friction. To address all of these challenges, **PromoShield** makes five key contributions:
- **Context-Scoped Multi-Relational Graph Pipeline:** Resolves bipartite explosion via spatial-temporal context scoping (`order_time`, `sku_id`, group size $\le 10$, inverse-degree weighting) and multi-relational edge integration ($r_1$–$r_8$), achieving 96.87% Louvain community purity on covered training nodes.
- **Mathematically Verified Leak-Free Target Encoding:** Implements 5-fold Out-of-Fold (OOF) and Leave-One-Out (LOO) Bayesian smoothed community encoders with unit-tested zero self-label contribution, quantifying and removing +0.0225 to +0.0683 PR-AUC leakage inflation.
- **Hybrid GraphSAGE + Stacking Ensemble & Calibration:** Combines 14 behavioral features, 8 graph/community metrics, OOF community priors, and 32-dim GraphSAGE embeddings (55 total features) into an XGBoost + LightGBM + CatBoost stacking ensemble achieving **0.7266 Test PR-AUC**, **0.8734 ROC-AUC**, and **100.00% Precision@100**, with chronological stability (**0.7192 Test PR-AUC**).
- **Explainable, Critic-Verified Agentic Triage:** Integrates exact TreeSHAP attributions with a LangGraph state machine (Risk, Behavior, Graph, Policy, Explainer, and Critic agents) enforcing human-in-the-loop adjudication.
- **Production Batch Scoring & Continuous Drift Monitoring:** Streams 2,962,344 unlabeled accounts via DuckDB in 37.86s and tracks feature/score stability with PSI, two-sample KS tests, and River ADWIN streaming drift detection.

---

## II. Related Work

**Graph-Based Fraud & Promotion Abuse Detection:** Prior work in anti-abuse has modeled collusive rings using dense subgraph mining (FRAUDAR [2]), multi-relation knowledge graph fusion (PromoGuardian [1]), and graph neural networks such as GraphSAGE [3] and DiG-In-GNN. PromoGuardian [1] introduced the PPA benchmark and demonstrated that fusing spatial-temporal and multi-relational signals outperforms single-account baselines by 2.1$\times$–5.0$\times$. PromoShield builds on the PPA benchmark while emphasizing leak-free OOF feature engineering, probability calibration, cost-sensitive thresholding, and explainable human-in-the-loop operations.

**Target Encoding & Leakage Auditing:** High-cardinality categorical/community priors are prone to severe overfitting and target leakage when computed globally [4]. PromoShield enforces strict out-of-fold Bayesian smoothing and validates pipeline integrity through label-permutation negative controls and unit-tested label-flip invariance.

**Explainable & Agentic AI in Fraud Operations:** TreeSHAP [5] provides exact polynomial-time Shapley attributions for tree ensembles. Recent multi-agent orchestration frameworks (LangGraph) allow LLM agents to query deterministic analytical APIs; however, unconstrained LLMs risk hallucinating numeric evidence. PromoShield pairs deterministic ML/DuckDB tools with an automated Critic verifier node and immutable provenance logging.

---

## III. Problem Formulation and Dataset

Let $\mathcal{G} = (\mathcal{V}, \mathcal{E}, \mathcal{R})$ denote a multi-relational user graph where $\mathcal{V}$ ($|\mathcal{V}| = 3,267,961$) represents user accounts and $\mathcal{E}$ ($|\mathcal{E}| \approx 10.01\text{M}$) denotes pairwise edges annotated across eight relation modalities $\mathcal{R} = \{r_1, \dots, r_8\}$. A subset $\mathcal{V}_L \subset \mathcal{V}$ ($|\mathcal{V}_L| = 305,617$; 68,533 fraud = 22.42%, 237,084 normal) carries ground-truth abuse labels $y_v \in \{0, 1\}$, while $\mathcal{V}_U = \mathcal{V} \setminus \mathcal{V}_L$ ($|\mathcal{V}_U| = 2,962,344$, 90.65%) is unlabeled. Transaction logs span 22,456,547 orders across May 13–28.

For reproducible ablation benchmarking, we construct a frozen modeling partition of $N = 63,179$ labeled accounts (13,336 fraud, 49,843 normal; 21.11% positive class prevalence) using stratified 70/15/15 splits (`seed=42`): 44,225 training, 9,477 validation, and 9,477 test accounts. Separately, we construct a strict chronological out-of-time split training on May 13–20 order histories and evaluating on May 20–28.

Given behavioral aggregates $\mathbf{x}_v^{\text{beh}}$, graph structural metrics $\mathbf{x}_v^{\text{graph}}$, and inductive neighborhood representations $\mathbf{z}_v^{\text{GNN}}$, our objective is to learn a calibrated risk estimator $\hat{p}_v = P(y_v = 1 \mid \mathbf{x}_v) \in [0, 1]$ that maximizes Precision-Recall AUC (PR-AUC) under class imbalance and routes accounts via Bayes-optimal cost thresholding.

---

## IV. Methodology

### A. Vectorized DuckDB Ingestion and Behavioral Aggregation
To process 22.45M CSV transactions within a 4GB memory budget, PromoShield streams raw logs through DuckDB into columnar Apache Parquet files, extracting 14 behavioral velocity and diversity features per account: `transaction_count`, `unique_skus`, `active_days`, `transactions_per_active_day`, and per-relation transaction and unique-entity counts across $r_1, r_3, r_6, r_7, r_8$.

### B. Diagnosing Bipartite Explosion and Context-Scoped Graph Construction
Unconstrained entity co-occurrence joins (`a.relation_value = b.relation_value`) create massive false-positive cliques: in our audit of `order_train.csv`, 90.56% of $r_7$ (coupon) user pairs purchased completely different SKUs and 88.34% transacted on different days (98.45% / 94.06% for $r_1$; 99.62% / 98.11% for $r_6$). PromoShield enforces spatial-temporal context scoping:
$$\text{Edge}(u_i, u_j) \iff (\text{order\_time}_i = \text{order\_time}_j) \land (\text{sku\_id}_i = \text{sku\_id}_j) \land (r_{k,i} = r_{k,j}) \land (|S_{ot,sku,r_k}| \le 10)$$
with inverse-degree weighting $w_e = 1 / \log_2(|S_{ot,sku,r_k}| + 1)$. Pruning to high-confidence edges ($|\mathcal{R}| \ge 2$ or $w \ge 2.0$) reduces 11,612,854 raw context edges to 695,040 edges across 644,373 nodes. Because `order_train.csv` omits private platform linkages ($r_2$ share links and $r_4$ retail stores) that carry peak fraud homophily ($r_4$: 84.00%, $r_2$: 81.05% in `edge.csv`), our production pipeline integrates all 8 modalities from `edge.csv` alongside Louvain modularity partitioning (199,500 communities across 3.27M users).

### C. Strictly Leak-Free Out-of-Fold Community Target Encoding
For any training node $i$ belonging to fold $\mathcal{F}_k$ ($K=5$) and Louvain community $\mathcal{C}(i)$, the smoothed community fraud prior is computed exclusively from the remaining $K-1$ folds:
$$\text{FraudRate}_{\text{OOF}}(i \in \mathcal{F}_k) = \frac{\sum_{j \in \mathcal{C}(i) \cap (\mathcal{D}_{\text{train}} \setminus \mathcal{F}_k)} y_j + \alpha \bar{y}_{\text{train},-k}}{|\mathcal{C}(i) \cap (\mathcal{D}_{\text{train}} \setminus \mathcal{F}_k)| + \alpha}, \quad \alpha = 10.0$$
Validation, test, and unlabeled inference nodes use aggregate statistics solely from $\mathcal{D}_{\text{train}}$, defaulting unseen communities to $\bar{y}_{\text{train}} = 0.2111$. Four automated unit tests verify exact zero self-label contribution under label-flipping perturbations.

### D. GraphSAGE Embeddings, Stacking Ensemble, and Isotonic Calibration
A 2-layer PyTorch Geometric GraphSAGE network (`SAGEConv`, hidden=64, output=32, dropout=0.2, trained for 25 epochs with class-weighted BCE loss) generates 32-dimensional topological embeddings. Concatenating 14 behavioral features, 7 structural degree features, `community_size`, `community_id_fraud_rate_oof`, and 32 GNN embeddings yields a 55-dimensional feature space. Three diverse gradient-boosted base learners (XGBoost, LightGBM, CatBoost) produce 5-fold OOF meta-features for a balanced Logistic Regression meta-learner.

To align predicted scores with empirical fraud probabilities, we apply Isotonic Regression calibration on the validation partition. Given false-negative fraud loss $C_{\text{FN}} = \$100$ and manual audit false-positive cost $C_{\text{FP}} = \$10$, the Bayes-optimal decision threshold is:
$$p^* = \frac{C_{\text{FP}}}{C_{\text{FN}} + C_{\text{FP}}} = \frac{10}{100 + 10} = 0.0909$$

### E. TreeSHAP, LangGraph Critic-Verified Agentic Tier, and Drift Monitoring
Local feature attributions are computed via exact TreeSHAP (`shap.TreeExplainer`). Borderline or high-risk cases are routed through a LangGraph state machine orchestrating six specialized nodes: Risk Scoring, Behavior Analysis, Graph Collusion Analysis, Policy Decision, Explainer Synthesis (Gemini 2.5 Flash with disk caching and deterministic fallback), and an independent Critic Verifier that audits claims against raw tool payloads before queuing cases for human review. Post-deployment monitoring scores all 2,962,344 unlabeled accounts in chunked DuckDB passes and computes Population Stability Index (PSI), two-sample Kolmogorov-Smirnov (KS) tests, and streaming River `ADWIN` ($\delta = 0.002$) drift alerts.

---

## V. Experimental Setup and Results

### A. Ablation Matrix and Leakage Audit
Table I summarizes the frozen 70/15/15 benchmark across feature groups and model families (`reports/graph_baselines_comparison.csv`, `reports/baseline_results.json`, and serialized stacking/GNN artifacts).

**Table I: Empirical Benchmark Matrix (Frozen 70/15/15 Split, $N=63,179$, Prevalence = 0.2111)**

| Configuration / Architecture | Feats | Val PR-AUC | Test PR-AUC | Test ROC-AUC | Test F1 | P@100 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Chance Baseline (Prevalence) | 0 | 0.2111 | 0.2111 | 0.5000 | — | 21.11% |
| Behavioral Only (LogReg) | 14 | 0.2051 | 0.2182 | 0.5119 | 0.3122 | 25.00% |
| Behavioral Only (Random Forest) | 14 | 0.2063 | 0.2120 | 0.4991 | 0.2831 | 25.00% |
| Behavioral Only (XGBoost) | 14 | 0.2105 | 0.2124 | 0.5056 | 0.3077 | 20.00% |
| Corrected Context Graph Only (XGB) | 8 | 0.2132 | 0.2097 | 0.4958 | 0.1259 | 20.00% |
| `edge.csv` Graph Only (LogReg, OOF) | 8 | 0.6380 | 0.6335 | 0.8296 | 0.5692 | 97.00% |
| `edge.csv` Graph Only (RF, OOF) | 8 | 0.7202 | 0.7238 | 0.8734 | 0.6400 | 97.00% |
| `edge.csv` Graph Only (XGBoost, OOF) | 8 | 0.7320 | **0.7295** | **0.8756** | 0.6324 | 97.00% |
| Combined PromoShield (LogReg, OOF) | 22 | 0.6369 | 0.6325 | 0.8290 | 0.5694 | 97.00% |
| Combined PromoShield (RF, OOF) | 22 | 0.6983 | 0.7046 | 0.8642 | 0.6249 | **100.00%** |
| Combined PromoShield (XGBoost, OOF) | 22 | 0.7231 | 0.7217 | 0.8709 | 0.6256 | 97.00% |
| GraphSAGE Standalone (PyG 2-layer) | 32 | 0.4680 | 0.4702 | 0.7484 | — | 88.00% |
| **Stacking Ensemble + GNN (XGB+LGBM+Cat)** | **55** | **0.7265** | **0.7266** | **0.8734** | **0.6197** | **100.00%** |
| Shuffled-Label Negative Control (XGB) | 22 | 0.2279 | 0.2215 | 0.5229 | — | 21.00% |
| Naive Leaked Target Encoding (XGB) | 22 | 0.7562 | 0.7442 | 0.8990 | 0.6364 | 99.00% |

Key findings: (1) Behavioral-only models yield 0.2124 Test PR-AUC, proving individual account velocity carries zero syndicate signal; (2) Multi-relational graph topology lifts Stacking+GNN Test PR-AUC to **0.7266** (+244% over chance) with **100.00% Precision@100** and **93.80% Precision@500**; (3) Naive leaked encoding inflates XGBoost Test PR-AUC by +0.0225 (and LogReg by +0.0683), which our OOF encoder removes; and (4) Shuffling training labels collapses Val PR-AUC to 0.2279, confirming genuine structural signal.

### B. Like-for-Like Graph Baselines, Multi-Seed Rigor, and Label-Bias Audit
To establish a direct benchmark against *PromoGuardian* [1] and prior graph detectors (`reports/like_for_like_table.csv`, `reports/like_for_like_and_rigor.json`), we evaluate fixed-threshold metrics alongside 5-seed mean $\pm$ std runs (`seeds = [42, 101, 202, 303, 404]`) and train-only GNN feature normalization:
- **Graph Baseline Comparison (Frozen Split, 21.11% Fraud):** A FRAUDAR-style greedy dense-subgraph peeling baseline achieves **0.3583 PR-AUC** (`0.6297` ROC-AUC, `0.3719` F1); standalone 2-layer **GraphSAGE** achieves **0.4723 PR-AUC** (`0.7512` ROC-AUC, `0.4711` F1@Val*, `91.00%` P@100); and a 2-layer multi-head **GAT** achieves **0.4624 PR-AUC** (`0.7373` ROC-AUC, `0.4542` F1@Val*, `86.00%` P@100). By contrast, **PromoShield Stacking+GNN** achieves **0.7262 Test PR-AUC** (`0.8729` ROC-AUC, `0.6404` F1@Val*, `100.00%` P@100), with a 5-seed mean of **0.7377 $\pm$ 0.0116 PR-AUC**, **0.8795 $\pm$ 0.0064 ROC-AUC**, and **99.60% $\pm$ 0.55% P@100** (vs. Behavioral-Only XGBoost **0.2108 $\pm$ 0.0031 PR-AUC**). Note that *PromoGuardian* [1] reports `P=0.9107, R=0.6992, F1=0.7911` on the full 5.69M-user evaluation (`1.68%` fraud + sampled unlabeled groups), whereas the public OSF release filters the graph to 3,267,961 test-window users (`21.11%` modeling prevalence).
- **Label-Construction Bias ($r_4$ Removal) & Small-Group Recall (`reports/label_bias_and_graph_ablations.json`):** Because *PromoGuardian* sampled additional normal accounts from 1,000 clean retail-store headers ($r_4$), we ablated $r_4$ completely from `edge.csv`. Removing $r_4$ shifts Test PR-AUC from **0.7814** to **0.6697** (**ROC-AUC 0.8403**, **97.00% P@100**, **92.42% Louvain purity**), and Behavior + No-$r_4$ Degrees (without community priors) still achieves **0.4371 PR-AUC** / **0.7212 ROC-AUC**—confirming genuine multi-relational signal beyond retail-store sampling bias. Across small communities (`<10` members, where *PromoGuardian* reports 85% of false negatives), PromoShield achieves **80.20% recall** (`0.9206` ROC-AUC) on the full graph and **56.11% recall** without $r_4$.
- **Group-Size Cap, Edge Weighting, Cost Sensitivity & Interactive Latency:** Relaxing the $r_7$ context cap from $10 \rightarrow 25 \rightarrow 50$ expands edges $13\times$ (`4.07M` $\rightarrow$ `53.17M`) while degrading label agreement (`0.6734` $\rightarrow$ `0.6546`). Sweeping $C_{\text{FN}}:C_{\text{FP}}$ from `2:1` ($p^*=0.3333$, F1 `0.6455`) to `20:1` ($p^*=0.0476$, Recall `97.10%`) demonstrates monotonic cost-triage trade-offs (`$5,580` to `$320,720` simulated net savings). Warm-cache FastAPI interactive triage latency measures `223.0ms` (`p50`) for scoring and `320.6ms`–`449.4ms` (`p50`) for triage, subgraphs, and TreeSHAP.

### C. Chronological Generalization and Calibration
On the held-out chronological split (`reports/chronological_evaluation_results.csv`, May 13–20 Train $\rightarrow$ May 20–28 Test), Combined PromoShield XGBoost achieves **0.7192 Test PR-AUC**, **0.8677 Test ROC-AUC**, **81.68% accuracy**, **0.6279 F1**, **97.00% P@100**, and **93.80% P@500**, exhibiting negligible decay ($\Delta = -0.0025$ vs. stratified XGBoost); Isotonic-calibrated chronological XGBoost attains **0.6420 F1** (`P=0.6250, R=0.6600`) at its validation-tuned F1 threshold (`0.3333`). Isotonic calibration reduces test Brier score from **0.1303** to **0.1015** (-22.1%). TreeSHAP global attributions identify `community_id_fraud_rate_oof` (mean |SHAP| = 1.2127), `degree` (0.2993), `gnn_emb_28` (0.2891), and `community_size` (0.1925) as dominant predictors.

### D. Adaptive Blinded Agent Evaluation, Batch Inference, and Drift Monitoring
- **Adaptive Agent Benchmark & Score+SHAP Ablation (`reports/agent_evaluation_benchmark_100_cases.csv`, `reports/agent_evaluation_summary.json`):** Across $N=100$ quarantined test cases (50 fraud, 50 normal) evaluated with adaptive routing and a Critic reject-and-revise loop, **32/100** low-risk cases followed the Fast-Path (`3.44s/case`, skipping subgraph extraction) vs. **68/100** on the Deep Graph Path (`4.92s/case`). Pre-Critic `raw_groundedness` and post-Critic `groundedness` both reached **100.00%** (`0` revisions/repairs needed), while decision routing at $p^* = 0.0909$ achieved **86.00% recall** (43/50 fraud cases), **63.24% precision**, **72.88% F1**, and **68.00% accuracy**—matching Score+SHAP thresholding (`1.24s/case`) with zero decision drift while adding Critic-verified dossiers and subgraph forensics.
- **Full-Graph Inductive Batch Inference (`reports/batch_inference_summary.json`):** Running a real inductive GraphSAGE forward pass across all **3,267,961** nodes and **20,024,898** directed edges (`15.39s` on CPU) eliminates zero-padded embeddings, followed by chunked DuckDB scoring of all **2,962,344** unlabeled accounts in **39.67s** (41.7 MB Parquet). Using the calibrated model ($p^* = 0.0909$, mean score `0.2274`), 13,208 unlabeled accounts were tiered `CRITICAL` ($\ge 0.80$), 264,641 `HIGH` (0.50–0.80), 781,616 `MEDIUM` (0.25–0.50), and 1,902,879 `LOW` (<0.25), routing 277,849 accounts to `RECOMMEND_RESTRICTION` (human-approved) and 845,904 to `AUTO_PASS`.
- **PSI / KS & River ADWIN Drift (`reports/drift_monitoring_snapshot.json`, `promoshield_drift_monitoring.png`, `promoshield_cost_sensitivity.png`):** Comparing 50,000 labeled reference records against 45,290 unlabeled production samples shows **18/22 features remain stable** (`transaction_count` PSI = 0.0085, `unique_skus` PSI = 0.0062, $r_1$–$r_8$ transaction counts PSI $\le 0.011$), while 4 graph topology features reflect labeled-vs-unlabeled selection shift (`community_size` PSI = 0.5183, `degree` PSI = 0.4177, `r6_degree` PSI = 0.2804; labeled mean degree 10.48 vs. unlabeled 5.58). Replacing zero-padded embeddings with real inductive GraphSAGE embeddings cut calibrated Score PSI by $9\times$ (from `3.2119` down to **0.3540**) and reduced River ADWIN alerts from 5 to 4 (`delta = 0.002`).

---

## VI. Limitations, Data Ethics, and Governance

First, because the 2,962,344 unlabeled accounts in the public PPA release carry no ground-truth labels, batch tier counts represent model predictions rather than verified fraud outcomes. Second, our $r_4$ ablation shows that while multi-relational signal remains strong without retail stores (**0.6697 PR-AUC**, **0.8403 ROC-AUC**), part of the full-graph lift relies on $r_4$ where *PromoGuardian*'s heuristic normal sampling clusters accounts by clean store headers; shared physical pickup hubs ($r_4$) or locations ($r_1$) can also co-locate genuine consumers. Third, our FastAPI layer operates at interactive analyst triage latency (`223`–`449ms` median) rather than sub-10ms inline checkout blocking, and cost-ratio savings are simulated under assumed cost ratios analyzed across $2:1$–$20:1$ in Section V-B. PromoShield therefore enforces strict human-in-the-loop governance: autonomous account terminations are prohibited, and every agent dossier undergoes Critic verification before analyst adjudication. All experiments use the public PPA release (`https://osf.io/rasje/`), which underwent IRB-approved de-identification (SHA-256 tokenization, geohashing, timestamp shifting, and sequential enumeration) under OSF academic research terms.

---

## VII. Conclusion

PromoShield demonstrates that combining context-scoped multi-relational graph analytics, strictly leak-free OOF target encoding, inductive GraphSAGE embeddings, and calibrated gradient-boosted stacking transforms promotion abuse detection from random chance (`0.2108 ± 0.0031` PR-AUC) to operational precision (**0.7377 ± 0.0116 Test PR-AUC**, **99.60% ± 0.55% Precision@100**). Paired with TreeSHAP explanations, adaptive Critic-verified LangGraph investigations, 39.67s multi-million-user batch scoring, and River ADWIN drift monitoring, the platform provides a reproducible blueprint for explainable e-commerce anti-abuse.

---

## References

[1] S. Li et al., "PromoGuardian: Detecting Promotion Abuse Fraud with Multi-Relation Fused Graph Neural Networks," in *Proc. IEEE Symp. Security and Privacy (SP)*, 2026, pp. 3873–3890.  
[2] B. Hooi et al., "FRAUDAR: Bounding Graph Fraud in the Face of Camouflage," in *Proc. ACM SIGKDD*, 2016, pp. 895–904.  
[3] W. L. Hamilton, R. Ying, and J. Leskovec, "Inductive Representation Learning on Large Graphs," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, 2017.  
[4] P. Veličković et al., "Graph Attention Networks," in *Proc. ICLR*, 2018.  
[5] Y. Dou et al., "Enhancing Graph Neural Network-based Fraud Detectors against Camouflaged Fraudsters (CARE-GNN)," in *Proc. ACM CIKM*, 2020, pp. 315–324.  
[6] Y. Liu et al., "Pick and Choose: A GNN-based Imbalanced Learning Approach for Fraud Detection (PC-GNN)," in *Proc. WWW*, 2021, pp. 3168–3177.  
[7] J. Zhang et al., "DiG-In-GNN: Discriminative Feature Guided GNN-based Fraud Detector against Inconsistencies in Multi-Relation Fraud Graph," in *Proc. AAAI*, vol. 38, 2024, pp. 9323–9331.  
[8] X. Zheng et al., "Friend or Foe? Mining Suspicious Behavior via Graph Capsule Infomax Detector against Fraudsters," in *Proc. ACM Web Conf. (WWW)*, 2024, pp. 2684–2693.  
[9] C. Wu et al., "TokenScout: Early Detection of Ethereum Scam Tokens via Temporal Graph Learning," in *Proc. ACM CCS*, 2024, pp. 956–970.  
[10] A. Zhou et al., "KnowGraph: Knowledge-Enabled Anomaly Detection via Logical Reasoning on Graph Data," in *Proc. ACM CCS*, 2024, pp. 168–182.  
[11] S. Ma et al., "Careful about what app promotion ads recommend! Detecting and explaining malware promotion via app promotion graph," in *Proc. NDSS*, 2025.  
[12] R. Zhang et al., "Identifying Incoherent Search Sessions: Search Click Fraud Remediation under Real-World Constraints," in *Proc. IEEE Symp. Security and Privacy (SP)*, 2025, pp. 93–111.  
[13] S. Kaufman, S. Rosset, C. Perlich, and O. Stitelman, "Leakage in Data Mining: Formulation, Detection, and Avoidance," *ACM Trans. Knowl. Discov. Data*, vol. 6, no. 4, 2012.  
[14] S. M. Lundberg et al., "From Local Explanations to Global Understanding with Explainable AI for Trees," *Nature Machine Intelligence*, vol. 2, pp. 56–67, 2020.
