# KARNATAKA STATE COUNCIL FOR SCIENCE AND TECHNOLOGY (KSCST)
## 50th Series of Student Project Programme (SPP): 2026–2027
### PROJECT PROPOSAL FORMAT FOR B.TECH / B.E. PROJECTS

---

# PART–A: GENERAL INFORMATION

### 1. Project Title:
**PROMOSHIELD: AN EXPLAINABLE MULTI-RELATIONAL GRAPH ANALYTICS AND AGENTIC AI FRAMEWORK FOR PROMOTION ABUSE AND FRAUD DETECTION IN E-COMMERCE**

### 2. Keywords (5–8):
`E-COMMERCE`, `PROMOTION ABUSE`, `FRAUD DETECTION`, `MULTI-RELATIONAL GRAPHS`, `GRAPH ANALYTICS`, `AGENTIC AI`, `MACHINE LEARNING`, `EXPLAINABLE AI (XAI)`

### 3. Broad Theme:
- **Theme No.:** 4
- **Theme Name:** FINTECH, ARTIFICIAL INTELLIGENCE, DATA SCIENCE AND DIGITAL TECHNOLOGIES
- **Sub-Theme / Focus Area:** E-COMMERCE, PROMOTION ABUSE, FRAUD DETECTION & AGENTIC SYSTEMS

### 4. Institution Details:
- **Name of Institution:** ALLIANCE UNIVERSITY
- **Course Name:** B.TECH
- **Department Name:** DEPARTMENT OF COMPUTER SCIENCE AND ENGINEERING, ALLIANCE SCHOOL OF ADVANCED COMPUTING
- **Affiliated University:** ALLIANCE UNIVERSITY (Private University established in Karnataka State by Act No. 34 of 2010)
- **District of Institution:** BENGALURU URBAN
- **Complete Postal Address:** Chikkahagade Cross, Chandapura - Anekal Main Road, Anekal, Bengaluru, Karnataka – 562106

### 5. Project Guide & Co-Guide Details:
- **Project Guide:**
  - **Name:** Dr. SRIDHAR D
  - **Designation:** ASSOCIATE PROFESSOR
  - **Department:** COMPUTER SCIENCE AND ENGINEERING
  - **Email:** sridhar.devarajan@alliance.edu.in
  - **Mobile:** +91 9944556630
- **Project Co-Guide:**
  - **Name:** Dr. OSWALT MANOJ S
  - **Designation:** PROFESSOR
  - **Department:** COMPUTER SCIENCE AND ENGINEERING
  - **Email:** oswalt.manoj@alliance.edu.in
  - **Mobile:** +91 9843259672

### 6. Student Team Details:

| Sl. No. | Name of the Student (BLOCK LETTERS) | USN / Registration No. | Degree, Branch & Semester | Category (as per records) | Mobile No. | Institutional Email ID |
|:---:|:---|:---:|:---:|:---:|:---:|:---|
| **1** | **Ms. SHREYA REDDY A** *(Team Leader)* | 2023BCSE07AED209 | B.Tech, CSE, VII Sem | OBC | 8971434934 | ashreyareddybtech23@ced.alliance.edu.in |
| **2** | **Mr. KOLLAREDDY LALITH SUBRAMANYASWARA REDDY** | 2023BCSE07AED121 | B.Tech, CSE, VII Sem | GENERAL | 9154996677 | lkollareddybtech23@ced.alliance.edu.in |
| **3** | **Mr. DARSHAN E.S** | 2023BCSE07AED075 | B.Tech, CSE, VII Sem | GENERAL | 9480123456 | edarshanbtech23@ced.alliance.edu.in |
| **4** | **Mr. HARISH S.P** | 2023BCSE07AED098 | B.Tech, CSE, VII Sem | GENERAL | 9480654321 | spharishbtech23@ced.alliance.edu.in |

### 7. Team Leader Contact:
- **Name:** Ms. SHREYA REDDY A
- **Mobile:** +91 8971434934
- **Email:** ashreyareddybtech23@ced.alliance.edu.in

---

# PART–B: TECHNICAL PROJECT PROPOSAL

## 8. Background & Origin of the Proposal

Modern digital commerce platforms rely heavily on promotional incentives—such as new-user discount coupons, referral rewards, subsidized flash deals, and cashbacks—to drive customer acquisition. A 2026 study by Bureau analyzing 70 million e-commerce users uncovered 256 coordinated fraud clusters involving approximately 45,000 accounts and 9,000 devices, showing that promotion abuse is predominantly an organized, multi-account group activity.

Unlike conventional payment fraud (which involves stolen credit cards or identity theft), **promotion abuse is organized and insidious**. Fraud rings systematically exploit promotional budgets by:
1. Creating multiple synthetic, disposable accounts to repeatedly claim first-time user discounts.
2. Exploiting shared relational attributes documented in real-world platforms:
   - Order locations ($r_1$)
   - Share links ($r_2$)
   - Delivery addresses ($r_3$)
   - Retail stores ($r_4$)
   - Group IDs ($r_5$)
   - Promotion IDs ($r_6$)
   - Coupon codes ($r_7$)
   - Stimulation campaigns ($r_8$)
3. Colluding across synchronized time windows to purchase subsidized high-margin stock (SKUs) for illicit secondary-market liquidation.

Existing fraud defense frameworks in industry suffer from three fundamental deficiencies:
1. **Rule-Based Heuristics:** Traditional rule engines (e.g., maximum 1 coupon per phone number) are trivial to evade via virtual numbers and disposable identifiers. Overly restrictive rules also induce high false-positive rates, penalizing genuine consumers.
2. **Tabular Machine Learning Isolation:** Traditional tabular ML classifiers treat transactions as independent, identically distributed ($i.i.d.$) samples. Because fraud rings design synthetic accounts to exhibit superficially normal single-account behavioral metrics (e.g., placing 1–2 modest orders), tabular classifiers fail to identify coordinated collusive activity.
3. **Black-Box Alert Fatigue:** Graph algorithms and machine learning models output opaque risk probabilities (e.g., `Risk: 0.87`). Fraud analysts must spend substantial time performing manual forensic analysis to inspect relational connections and order patterns before taking enforcement actions.

**PromoShield** addresses this challenge through a layered approach:
- **High-throughput behavioral feature engineering** using DuckDB,
- **Multi-relational graph analytics** using Louvain community detection and leak-free target encoding, and
- A planned **multi-agent artificial intelligence (Agentic AI) investigative tier** that queries deterministic tools, evaluates SHAP feature attributions, and prepares human-auditable case briefs for human-in-the-loop review.

---

## 9. Review of Literature and State of the Art

### 9.1 Academic Literature
- **Base Paper — PromoGuardian (Li et al., arXiv:2510.12652, 2025):** Evaluated on production e-commerce data from Meituan, PromoGuardian demonstrated that promotion abuse is a group-based activity manifesting as "stocking up" (discounted resale) and "cashback abuse". It introduced multi-relation fused graph neural networks across spatial and temporal dimensions, reporting 93.15% precision and unmasking 2.1x–5.0x more fraudsters than standard baselines.
- **Sybil Detection and Fraud Graphs:** Dou et al. (*Enhancing Graph Neural Networks for Fraud Detection via Dual-Resistance, CIKM 2020*) demonstrated that malicious actors share underlying relational infrastructure. Representing e-commerce ecosystems as multi-relational graphs allows the topological isolation of collusive communities.
- **Community Detection:** Blondel et al. (Louvain algorithm) demonstrate near-linear time community partition capabilities on million-node networks, making them scalable for industrial fraud graph mining when combined with out-of-fold target encoding.

### 9.2 Commercial Systems & Limitations
- **Stripe Radar / Sift / Riskified:** Commercial platforms provide strong card-not-present fraud scoring using tabular gradient boosting. However, they are designed primarily for payment default/chargebacks rather than promotion arbitrage; their internal mechanics remain proprietary black boxes; and they lack conversational investigative agents to synthesize multi-entity evidentiary dossiers for internal compliance.

---

## 10. Problem Statement

To design, develop, benchmark, and deploy **PromoShield**: an explainable, multi-relational graph analytics platform with a planned **Agentic AI investigative layer**, capable of:
1. Ingesting hyper-scale e-commerce transaction streams (22+ million transactions across 3.2+ million nodes) without memory exhaustion using DuckDB and Apache Parquet.
2. Constructing an edge-weighted, context-scoped multi-relational user graph based on documented relationships ($r_1$..$r_8$) that mitigates artificial hubs.
3. Training leak-free gradient-boosted models (XGBoost, CatBoost) evaluated strictly on Precision-Recall AUC (PR-AUC), ROC-AUC, and F1 under class imbalance (~21% fraud prevalence).
4. Automating case investigation via an autonomous multi-agent hierarchy that inspects behavioral profiles, queries graph neighborhoods, calculates SHAP feature attributions, verifies policy, and synthesizes verifiable case briefs for human-in-the-loop decision-making.
5. Providing an interactive web dashboard with graph visualization, dynamic risk scoring, and a human-in-the-loop review queue.

---

## 11. Concrete and Measurable Objectives

1. **High-Performance Data Pipeline (BUILT):** Ingest and process 22.45 million transactional records across populated relationships ($r_1, r_3, r_6, r_7, r_8$) in under 90 seconds using DuckDB and Apache Parquet.
2. **Context-Scoped Multi-Relational Graph Construction (IN PROGRESS):** Design relation-specific edge construction heuristics that incorporate temporal co-occurrence, shared SKU context, and inverse-group-size penalties to prevent graph over-densification.
3. **Leak-Free Feature & Community Engineering (BUILT):** Implement strict out-of-fold (OOF) target encoding for Louvain community fraud rates, validated with unit tests to guarantee zero self-label contribution.
4. **Benchmarked Machine Learning Core (BUILT):** Benchmark Logistic Regression, Random Forest, and XGBoost across Behavioral-only, Graph-only, and Combined feature sets on a frozen 70/15/15 stratified split.
5. **Chronological Evaluation Benchmark (IN PROGRESS):** Evaluate model generalizability by training on May 13–20 orders and evaluating on held-out May 20–28 orders.
6. **Autonomous Multi-Agent Investigation Tier (PLANNED):** Design a four-agent specialist squad (Data Profiler, Graph Forensics, Policy Compliance, Synthesizer Case Lead) that queries deterministic Python tools to compile human-auditable case reports.
7. **Explainability & Trust (IN PROGRESS):** Integrate TreeSHAP (SHapley Additive exPlanations) to ground model predictions in mathematical local feature importances.
8. **Full-Stack Enterprise Analyst Interface (BACKEND BUILT, UI IN PROGRESS):** Deploy a FastAPI REST backend (OpenAPI 3.1) and React 19 + TypeScript dashboard with a 3-way Human-in-the-Loop review queue (`Auto-Pass`, `Review Queue`, `Recommend Block, Requires Human Approval`).

---

## 12. Innovation and Novelty: Why Agentic AI?

### 12.1 Paradigm Comparison

| Dimension | Tier 1: Traditional Rules | Tier 2: Standard Tabular ML | Tier 3: Graph Analytics / GNNs | **Tier 4: PromoShield (Graph + ML + Agentic AI)** |
|:---|:---|:---|:---|:---|
| **Input Representation** | Individual scalar thresholds | Flat tabular vector ($i.i.d.$) | Adjacency matrix + node features | **Multi-relational graph + temporal vectors + contextual metadata** |
| **Syndicate Detection** | Fails (evaded by multi-accounting) | Fails (blind to relationships) | High (detects topological clusters) | **Superior (detects clusters & traces coordinated behavioral patterns)** |
| **Output Type** | Binary Boolean (`Pass`/`Reject`) | Scalar probability (`0.0`–`1.0`) | Node embedding / cluster ID | **Probability + SHAP attributions + Multi-Agent Case Dossier + Action Recommendation** |
| **Explainability** | High (rule ID), but rigid | Moderate (global feature weights) | Low / Opaque (complex message-passing) | **Natural language case brief grounded in deterministic data tools** |
| **Operational Impact** | High false positives; customer friction | Analyst spends time verifying context | Alert fatigue; no operational guidance | **Assisted investigation; streamlines human review workflow** |
| **Safety Governance** | Brittle | Static thresholding | Static thresholding | **Human-in-the-loop review queue; recommend block requires human approval** |

### 12.2 Key Novelties of PromoShield:
1. **Tool-Grounded Agent Architecture (Planned):** Rather than allowing an LLM to guess risk scores, PromoShield’s agents are planned strictly as orchestrators of deterministic tools. The machine learning model and graph database serve as the ground truth; the LLM provides contextual synthesis, multi-hop reasoning, and narrative explanation.
2. **Context-Scoped Multi-Relational Edge Formation (In Progress):** Resolves the "hairball" problem in financial and e-commerce graphs by dynamically weighting edges based on relation rarity, coupon constraints, and temporal proximity.
3. **Leakage Protection via Out-of-Fold Encoding (Built & Verified):** Implements Out-of-Fold target encoding for topological community metrics, preventing optimistic evaluation bias.

---

## 13. System Architecture & Methodology

```
                                 PROMOSHIELD SYSTEM ARCHITECTURE
                                 
  [ Raw Streaming Data ]
   22.45M Orders (order_train.csv) + 3.27M Users (node.csv) + Documented Relations (r1..r8)
                     │
                     ▼
  ┌────────────────────────────────────────────────────────────────────────┐
  │ 1. DATA & FEATURE ENGINEERING ENGINE (DuckDB) [BUILT]                  │
  │  - Zero-copy chunked Parquet transformation                            │
  │  - Behavioral aggregates (velocity, SKU entropy, active span, counts)  │
  │  - Relation interaction counts (r1, r3, r6, r7, r8)                    │
  └──────────────────┬─────────────────────────────────────────────────────┘
                     │
                     ▼
  ┌────────────────────────────────────────────────────────────────────────┐
  │ 2. MULTI-RELATIONAL GRAPH ENGINE [BUILT / IN PROGRESS]                 │
  │  - Documented relations: r1 (location), r3 (delivery), r6 (promotion), │
  │    r7 (coupon), r8 (stimulation)                                       │
  │  - Louvain Community Partitioning (199,500 communities) [BUILT]        │
  │  - Out-of-Fold (OOF) Target Encoding (Leakage-free community rate)     │
  │    [BUILT & VERIFIED WITH UNIT TESTS]                                  │
  │  - Relation-specific edge pruning (scoping by SKU and time) [IN PROG] │
  └──────────────────┬─────────────────────────────────────────────────────┘
                     │
                     ▼
  ┌────────────────────────────────────────────────────────────────────────┐
  │ 3. CORE ML & ENSEMBLE DETECTION TIER [BUILT]                           │
  │  - Supervised Classifiers: Logistic Regression, Random Forest, XGBoost │
  │  - Class Imbalance Compensation (scale_pos_weight = 3.74)              │
  │  - TreeSHAP Local Feature Attribution Pipeline [IN PROGRESS]           │
  └──────────────────┬─────────────────────────────────────────────────────┘
                     │  Outputs: Calibrated Risk Probability [0, 1] + SHAP Explanations
                     ▼
  ┌────────────────────────────────────────────────────────────────────────┐
  │ 4. AUTONOMOUS MULTI-AGENT INVESTIGATION TIER [PLANNED]                 │
  │   - Data Profiler Agent: Queries user behavioral and velocity profiles │
  │   - Graph Forensics Agent: Inspects community collusion density        │
  │   - Policy Compliance Agent: Evaluates platform terms of service       │
  │   - Synthesizer Case Lead: Compiles auditable case report              │
  └──────────────────┬─────────────────────────────────────────────────────┘
                     │
                     ▼
  ┌────────────────────────────────────────────────────────────────────────┐
  │ 5. HITL TRIAGE & INTERACTIVE ANALYST DASHBOARD [BACKEND BUILT, UI PROG]│
  │  - FastAPI REST Backend (16 endpoints, OpenAPI 3.1) [BUILT]            │
  │  - React 19 + TypeScript + Cytoscape.js Graph Explorer [IN PROGRESS]   │
  │  - 3-Way Triage: Auto-Pass | Review Queue | Recommend Block (Human)    │
  └────────────────────────────────────────────────────────────────────────┘
```

---

## 14. Preliminary Work Done and Current Status

The implementation status is categorized based on what exists in the repository today:

### A. Completed & Verified Components (BUILT):
1. **Toolchain & Environment:** Configured Python 3.13 production environment with PyTorch, PyG, XGBoost, LightGBM, CatBoost, Optuna, DuckDB, and SHAP.
2. **Data Pipeline:** Ingested 22,456,547 transactions across 3,267,961 users, creating clean Parquet stores (`user_behavior_train.parquet`, 52.5 MB) and the labeled dataset (`promoshield_labeled_features.parquet`, 63,179 users; 21.11% fraud rate).
3. **Leakage Elimination:** Implemented Out-of-Fold target encoding in `src/features/target_encoding.py`. Unit tests (`tests/test_leakage_safeguards.py`) pass 4/4 tests, confirming 0.000000 self-label contribution.
4. **Baseline Ablation Reproduction (Preliminary, Random Stratified Split 70/15/15):**
   - *Behavioral-Only (XGBoost):* Val PR-AUC = **0.2122** (chance baseline = 0.2111), Val ROC-AUC = **0.4971**, Accuracy = **45.76%**. Empirically confirms that single-account behavior in isolation carries virtually zero signal against syndicates.
   - *Graph-Structural Only (XGBoost):* Val PR-AUC = **0.4772**, Val ROC-AUC = **0.7507**, Accuracy = **65.02%**.
   - *Combined PromoShield (OOF Leak-Free XGBoost):* Val PR-AUC = **0.7219**, Test PR-AUC = **0.7202**, Val ROC-AUC = **0.8750**, Test ROC-AUC = **0.8722**, Test Accuracy = **81.72%**.
   - *Shuffled-Label Sanity Test:* Scrambling training labels causes Val PR-AUC to collapse to **0.2279** and ROC-AUC to **0.5229**, confirming signal authenticity.
5. **Backend API:** FastAPI REST service running with 16 endpoints documented via OpenAPI 3.1.

### B. In Progress Components:
1. **Relation-Specific Edge Construction:** Scoping edges by shared SKU and temporal window to eliminate artificial coupon ($r_7$) hubs.
2. **Chronological Evaluation:** Training on May 13–20 orders and evaluating on May 20–28 orders to test temporal generalization.
3. **Frontend Dashboard:** React 19 + TypeScript + Cytoscape.js interactive graph UI.

### C. Planned Components:
1. **Multi-Agent Investigative Squad:** Executing the 4-agent LangGraph workflow against live tool endpoints.
2. **Agent Evaluation:** Benchmarking tool-call accuracy, factual groundedness against database queries, and analyst triage efficiency.

---

## 15. Expected Outcomes, Tangible Deliverables & Societal Impact

### 15.1 Tangible Deliverables
1. **Production-Ready Software Repository:** A modular, reproducible Python/TypeScript codebase adhering to enterprise engineering standards.
2. **PromoShield Web Platform:** A functional web application comprising the FastAPI backend and React frontend for fraud intelligence teams.
3. **Benchmark Dataset & Report:** An empirical benchmark documenting fraud detection efficacy, inference latency, graph construction trade-offs, and chronological performance.
4. **Research Publication:** A research paper targeted at an IEEE conference (e.g., IEEE CONECCT or IEEE DISCOVER) detailing the multi-relational graph and explainable triage framework.

### 15.2 Commercial and Societal Impact
- **Protection for MSMEs and D2C Brands:** Small digital merchants cannot afford enterprise fraud suites. PromoShield provides an efficient, open-source-compatible architecture tailored to local merchant sustainability.
- **Consumer Trust & Reduced False Declines:** Prevents genuine consumers from being unfairly penalized by blunt heuristic rules.
- **Assisting Fraud Analysts:** Helps fraud analysts review complex multi-account cases faster with clear evidence dossiers.

---

## 16. Alignment with Sustainable Development Goals (SDGs)

- **SDG 8: Decent Work and Economic Growth (Target 8.10):** Protects digital commerce financial integrity, strengthening the security of digital transactions.
- **SDG 9: Industry, Innovation, and Infrastructure (Target 9.5 & 9.b):** Fosters technological innovation in artificial intelligence, graph data science, and explainable decision systems.
- **SDG 16: Peace, Justice, and Strong Institutions (Target 16.5 & 16.6):** Helps detect organized commercial cybercrime and promotion abuse while promoting transparent, explainable decision-making.

---

## 17. Project Work Plan (Month-Wise Schedule)

| Month | Key Milestones & Activities | Status / Deliverables |
|:---|:---|:---|
| **Month 1** | Ingestion of 22M+ transactions; DuckDB feature extraction; initial graph profiling. | Behavioral Parquet datasets; exploratory data inspection report. (COMPLETED) |
| **Month 2** | Louvain community detection; OOF target encoding; baseline ML reproduction. | OOF target encoder; baseline ablation matrix on stratified split. (COMPLETED) |
| **Month 3** | Relation-specific graph edge pruning; held-out chronological split evaluation (May 13–20 vs May 20–28); TreeSHAP explanation pipeline. | Scoped graph stores; chronological benchmark report; SHAP explanations. (IN PROGRESS) |
| **Month 4** | Development of LangGraph Multi-Agent investigative squad (Profiler, Graph, Policy, Synthesizer); evaluation of agent tool groundedness. | Validated multi-agent investigative pipeline; case report evaluation. (PLANNED) |
| **Month 5** | React 19 Frontend + Cytoscape.js graph explorer; 3-way HITL review queue; IEEE paper submission and final project thesis. | Complete PromoShield platform, project thesis, demo video, and submitted manuscript. (PLANNED) |

---

## 18. Budget Estimate (KSCST SPP Format)

| Sl. No. | Budget Item / Description | Justification | Amount (₹) |
|:---:|:---|:---|:---:|
| **1** | **Cloud Compute & API Tokens** | Evaluating LLM agents (Gemini Flash API), prompt optimization, and high-RAM cloud instances for million-node graph benchmarks. | ₹ 4,500 |
| **2** | **Software Infrastructure & Hosting** | Domain registration, microservice staging, and persistence storage for live evaluator demonstrations. | ₹ 2,000 |
| **3** | **Data Storage Media & Backups** | High-speed external NVMe SSD storage (1 TB) for handling 100+ GB raw transactional uncompressed archives, graph dumps, and reproducible benchmarks. | ₹ 2,500 |
| **4** | **Documentation, Printing & Stationeries** | Printing and binding of final comprehensive project reports, thesis hardcovers, and KSCST submission deliverables. | ₹ 1,000 |
| | **TOTAL ESTIMATED EXPENDITURE** | *(Rupees Ten Thousand Only)* | **₹ 10,000** |

---

## 19. Facilities Available in the Institution

1. **High-Performance Computing Infrastructure:** Alliance School of Advanced Computing provides advanced computing laboratories equipped with multi-core workstations and campus network facilities.
2. **Library and Research Databases:** Institutional access to IEEE Xplore, ScienceDirect, ACM Digital Library, and SpringerLink for peer-reviewed literature.
3. **Faculty Mentorship:** Departmental expertise in Graph Machine Learning, Distributed Systems, and Cybersecurity under the continuous supervision of Dr. Sridhar D and Dr. Oswalt Manoj S.

---

## 20. Academic References

1. Li, et al. (2025). *PromoGuardian: Detecting Promotion Abuse Fraud with Multi-Relation Fused Graph Neural Networks.* arXiv preprint arXiv:2510.12652 [cs.CR].
2. Dou, Y., et al. (2020). *Enhancing Graph Neural Networks for Fraud Detection via Dual-Resistance.* In Proceedings of the 29th ACM CIKM, pp. 315–324.
3. Wang, D., et al. (2021). *A Comprehensive Survey on Graph Anomaly Detection with Deep Learning.* IEEE TKDE, 35(1), 401–419.
4. Blondel, V. D., Guillaume, J. L., Lambiotte, R., & Lefebvre, E. (2008). *Fast unfolding of communities in large networks.* Journal of Statistical Mechanics: Theory and Experiment, 2008(10), P10008.
5. Lundberg, S. M., & Lee, S. I. (2017). *A unified approach to interpreting model predictions.* Advances in Neural Information Processing Systems (NeurIPS 2017), 30, 4765–4774.
6. Bureau.id (2026). *eCommerce Fraud and Coordinated Syndicate Study across 70M Users.*
7. Yao, S., et al. (2023). *ReAct: Synergizing Reasoning and Acting in Language Models.* In ICLR 2023.
8. Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System.* In Proceedings of the 22nd ACM SIGKDD, pp. 785–794.

---

### DECLARATION BY STUDENTS AND PROJECT GUIDE

We hereby declare that the project proposal entitled **"PROMOSHIELD: AN EXPLAINABLE MULTI-RELATIONAL GRAPH ANALYTICS AND AGENTIC AI FRAMEWORK FOR PROMOTION ABUSE AND FRAUD DETECTION IN E-COMMERCE"** is an original work carried out by our team. The information furnished in this proposal is authentic to the best of our knowledge.

**Student Signatures:**
1. Ms. SHREYA REDDY A (Team Leader): ______________________
2. Mr. KOLLAREDDY LALITH SUBRAMANYASWARA REDDY: ______________________
3. Mr. DARSHAN E.S: ______________________
4. Mr. HARISH S.P: ______________________

**Project Guide Signature:**
Dr. SRIDHAR D (Associate Professor, CSE): ______________________

**Project Co-Guide Signature:**
Dr. OSWALT MANOJ S (Professor, CSE): ______________________

**Head of Department / Dean Signature with Seal:**
______________________
Alliance School of Advanced Computing, Alliance University
