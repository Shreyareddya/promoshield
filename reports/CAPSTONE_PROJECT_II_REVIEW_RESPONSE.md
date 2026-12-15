# PromoShield: Capstone Project-II Review Response
**Department of Computer Science & Engineering, Alliance University**  
**Team Members:**  
1. Ms. SHREYA REDDY A (2023BCSE07AED209) – Team Leader  
2. Mr. KOLLAREDDY LALITH SUBRAMANYASWARA REDDY (2023BCSE07AED121)  
3. Mr. DARSHAN E.S (2023BCSE07AED075)  
4. Mr. HARISH S.P (2023BCSE07AED098)  
**Project Guide:** Dr. SRIDHAR D (Associate Professor, CSE)  
**Project Co-Guide:** Dr. OSWALT MANOJ S (Professor, CSE)  

---

### *1. Base Paper Details*
- **Title of the Base Paper:**  
  *PromoGuardian: Detecting Promotion Abuse Fraud with Multi-Relation Fused Graph Neural Networks* (Li et al., 2025)
- **DOI / ArXiv Identifier:**  
  `arXiv:2510.12652` [cs.CR / cs.LG] (DOI: [https://doi.org/10.48550/arXiv.2510.12652](https://doi.org/10.48550/arXiv.2510.12652))
- **Dataset Link:**  
  Public Promotion Abuse (PPA) Dataset (Meituan e-commerce benchmark):  
  [https://github.com/0xllssFF/PromoGuardian](https://github.com/0xllssFF/PromoGuardian)  
  *(Archive: 22.45M transactions, 3.27M users, 8 anonymized multi-relational attributes: $r_1$ order location, $r_2$ share link, $r_3$ delivery, $r_4$ retail store, $r_5$ group ID, $r_6$ promotion, $r_7$ coupon, $r_8$ stimulation)*
- **Algorithm(s) Used in Base Paper:**  
  Multi-Relation Fused Graph Neural Network (TransR knowledge graph embedding for multi-relational fusion, spatial-temporal graph representation, attention-based neighbor aggregation, and semi-supervised autoencoder).  
  *Benchmark Baselines evaluated in paper:* GraphSAGE, FRAUDAR, GFDN, COFRAUD, DiG-In-GNN.
- **Reported Performance:**  
  In the imbalanced promotion abuse domain, the paper reports a peak **Precision of 93.15%** and unmasks **2.1x to 5.0x more fraudsters** compared to conventional fraud detectors. (Raw accuracy is not reported in the paper due to heavy class imbalance).

---

### *2. Action Plan Based on Capstone Project-I Review*
- **Review Comments and Suggestions Received:**
  1. *Significance & Context:* Clarify why promotion abuse requires specialized detection compared to standard payment/credit card fraud.
  2. *Data Leakage Prevention:* Scrutinize graph-derived target statistics (e.g., community fraud rates) to ensure zero data leakage between train, validation, and test splits.
  3. *Scale & Efficiency:* Ensure the architecture scales to millions of transactions without memory exhaustion.
  4. *Explainability & Actionability:* Black-box risk scores are insufficient for fraud operations; provide human-understandable explanations and an analyst interface.
- **Actions Taken to Address Review Comments:**
  1. *Benchmark & Need:* Grounded the problem in empirical data (Bureau 2026 study of 70M users revealing 256 coordinated syndicates across 45,000 accounts) demonstrating that multi-accounting renders single-account checks ineffective.
  2. *Leakage Elimination:* Formulated and validated a strict K-Fold Out-of-Fold (OOF) community target encoder (`tests/test_leakage_safeguards.py` passes 4/4 unit tests, verifying zero self-label leakage).
  3. *High-Speed Pipeline:* Implemented zero-copy streaming data ingestion using DuckDB + Apache Parquet, processing 22.45M rows in under 90 seconds.
  4. *Explainable & Agentic Tier:* Integrated TreeSHAP for local feature attributions and designed a 4-agent investigative squad with a 3-way Human-in-the-Loop review queue.
- **Pending Tasks and Improvements to be Completed:**
  1. Complete relation-specific graph pruning (scoping edges by shared SKU and temporal windows for coupon relation $r_7$ to eliminate spurious hubs).
  2. Conduct held-out chronological split evaluation (May 13–20 train $\rightarrow$ May 20–28 test).
  3. Complete the React 19 + Cytoscape.js interactive graph dashboard integration.
  4. Finalize and submit the IEEE conference manuscript.

---

### *3. Implementation Status*
- **Status:** **In Progress (75% Complete)**  
  *(Data pipeline, leak-free target encoder, Louvain graph partitioner, baseline ML matrix, TreeSHAP explainer, FastAPI REST service with 16 endpoints, and React 19 frontend UI scaffolding are completed and operational).*

---

### *4. Implementation Details*
- **Dataset Link:**  
  PPA Dataset: [https://github.com/0xllssFF/PromoGuardian](https://github.com/0xllssFF/PromoGuardian) (22,456,547 transactions, 3,267,961 users; labeled subset of 63,179 users with 21.11% positive fraud rate).
- **Algorithm(s) Implemented:**
  1. *Data Engineering (BUILT):* Vectorized DuckDB transactional aggregation (14 velocity/span features).
  2. *Graph Analytics (BUILT / IN PROG):* Louvain modularity clustering on multi-relational user graph (199,500 communities); relation-specific edge pruning in progress.
  3. *Target Encoding (BUILT):* Out-of-Fold (OOF) Community Fraud Rate Encoder (validated with unit tests).
  4. *Machine Learning Classifiers (BUILT):* Logistic Regression, Random Forest, XGBoost, and CatBoost across three feature spaces.
  5. *Explainability (IN PROG):* TreeSHAP for per-user risk driver attribution.
  6. *Agentic AI & API (BACKEND BUILT, AGENTS PLANNED):* Multi-agent investigative orchestration backed by FastAPI (OpenAPI 3.1) and React 19 + Cytoscape.js.
- **Performance & Accuracy Achieved:**  
  *(All results below are **preliminary on a frozen random stratified 70/15/15 split**; held-out chronological split evaluation on May 13–20 train vs May 20–28 test is currently in progress):*
  - **Behavioral-Only Features (Ablation Baseline, XGBoost):**
    - Accuracy: **45.76%** | Val PR-AUC: **0.2122** (chance baseline: 0.2111) | Val ROC-AUC: **0.4971**  
    *(Empirically proves that individual user behavior in isolation carries virtually zero signal against coordinated syndicates).*
  - **Graph-Structural Features Only (XGBoost):**
    - Accuracy: **65.02%** | Val PR-AUC: **0.4772** | Val ROC-AUC: **0.7507**
  - **Combined PromoShield (Behavioral + Graph + Leak-Free OOF Target Encoding, XGBoost):**
    - **Test Classification Accuracy: 81.72%** (Val Accuracy: 81.69%)
    - **Test PR-AUC: 0.7202** (Val PR-AUC: 0.7219; over 3.4x higher than random chance baseline)
    - **Test ROC-AUC: 0.8722** (Val ROC-AUC: 0.8750)
    - **Fraud-Class F1-Score: 0.6301** (Val F1: 0.6311)
  - **Shuffled-Label Sanity Test:** When training labels were randomly scrambled, validation PR-AUC collapsed to **0.2279** and ROC-AUC to **0.5229**, confirming signal authenticity.

---

### *5. IEEE Article Status*
- **Status:** **Draft in Progress**  
  *(Literature review, problem formulation, leakage mitigation formulation, system architecture diagrams, and baseline ablation tables completed; experimental section being updated with chronological evaluation and agent groundedness metrics).*

---

### *6. Schedule for Capstone Project-II*
- **Proposed Implementation Timeline & Milestones:**
  - **Weeks 1–2 (Dec 1 – Dec 14):** Finalize relation-specific graph pruning rules and execute held-out chronological split evaluation (May 13–20 train $\rightarrow$ May 20–28 test).
  - **Weeks 3–4 (Dec 15 – Dec 28):** Hyperparameter tuning (Optuna), TreeSHAP feature explanation validation, and model artifact freezing.
  - **Weeks 5–6 (Dec 29 – Jan 11):** Connect the 4-agent investigative squad to live FastAPI endpoints; benchmark agent tool groundedness against database queries.
  - **Weeks 7–8 (Jan 12 – Jan 25):** Full-stack integration of React 19 + Cytoscape.js dashboard; end-to-end testing of 3-way Human-in-the-Loop review queue (`Auto-Pass`, `Review Queue`, `Recommend Block, Requires Human Approval`).
  - **Weeks 9–10 (Jan 26 – Feb 10):** IEEE manuscript finalization, internal review with Dr. Sridhar D, and conference paper submission.
- **Planned Review Checkpoints:**
  - *Checkpoint 1 (Dec 15):* Verification of corrected graph construction and chronological benchmark results.
  - *Checkpoint 2 (Jan 12):* Demonstration of the Multi-Agent investigative workflow and case report synthesis.
  - *Checkpoint 3 (Feb 02):* Full-stack live dashboard demonstration and final IEEE paper draft sign-off.
- **Target IEEE Conferences Shortlisted:**
  1. *IEEE CONECCT* (IEEE International Conference on Electronics, Computing and Communication Technologies – IEEE Bangalore Section)
  2. *IEEE DISCOVER* (IEEE International Conference on Distributed Computing, VLSI, Electrical & Electronics Applications)
  3. *IEEE TEMSCON / IEEE Flagship AI & Data Science Conferences*
- **Expected IEEE Paper Submission Timeline:** **February 2026**
