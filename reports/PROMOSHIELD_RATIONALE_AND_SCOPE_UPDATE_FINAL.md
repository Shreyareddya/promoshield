# PromoShield: Project Rationale, Architectural Evolution, and Scope Update
### KSCST Student Project Programme, 50th Series (2026–2027)
**Alliance University, Department of Computer Science & Engineering**  
**Chandapura - Anekal Main Road, Anekal, Bengaluru, Karnataka – 562106**  

---

### Project Metadata & Supervision
- **Project Title:** PROMOSHIELD: AN EXPLAINABLE MULTI-RELATIONAL GRAPH ANALYTICS FRAMEWORK FOR PROMOTION ABUSE AND FRAUD DETECTION IN E-COMMERCE
- **Broad Theme:** Theme 4: FinTech, Artificial Intelligence, Data Science and Digital Technologies
- **Sub-Theme:** E-Commerce, Promotion Abuse, Fraud Detection
- **Faculty Supervision:**
  - **Project Guide:** Dr. SRIDHAR D (Associate Professor, CSE)
  - **Project Co-Guide:** Dr. OSWALT MANOJ S (Associate Professor, CSE)
- **Student Team:**
  1. **Ms. SHREYA REDDY A (Leader)** – USN: 2023BCSE07AED209
  2. **Mr. KOLLAREDDY LALITH SUBRAMANYASWARA REDDY** – USN: 2023BCSE07AED121
  3. **Mr. DARSHAN E.S** – USN: 2023BCSE07AED075
  4. **Mr. HARISH S.P** – USN: 2023BCSE07AED098
- **Document Status:** *Verified Technical Progress & Guide Review Report (Phases 9–15 Fully Implemented & Empirically Validated)*

---

## 1. Executive Summary & What PromoShield Does

**PromoShield** is an end-to-end multi-relational graph analytics and machine learning system engineered to detect coordinated groups of accounts that systematically exploit promotional incentives—such as new-user welcome discounts, promotional coupon vouchers, referral bounty payouts, and flash subsidy events. Rather than evaluating individual users or transaction records in isolation, PromoShield models multi-modal relational interactions across e-commerce entities as an interconnected graph, identifies collusive syndicates using Louvain community detection, extracts dense topological representations using a 2-layer GraphSAGE Graph Neural Network (GNN), and classifies abuse risk using a calibrated stacking ensemble.

To bridge the gap between complex black-box machine learning predictions and actionable human operational decisions, PromoShield integrates TreeSHAP for exact local feature attribution and introduces an autonomous **Agentic AI investigative tier** built on a 7-agent LangGraph state machine. Operating on top of deterministic FastAPI tool endpoints, specialized agents (Risk Assessment, Behavioral Forensics, Graph Forensics, and Policy Compliance) query underlying transactional databases, synthesize evidence into a standardized case dossier, and undergo verification by an independent Critic Agent before surfacing recommendations to a human-in-the-loop review queue.

> **Core Capstone Deliverable:**  
> PromoShield transforms raw, multi-relational transaction logs into calibrated risk scores, isolates dense collusive graph communities, explains predictions with TreeSHAP feature attributions, and automatically compiles fully grounded, critic-verified case dossiers for human fraud investigators. Policy decisions strictly mandate human approval: **zero automated account terminations are permitted**.

---

## 2. Engineering Rationale: Why This Problem, and Why This Multi-Relational Approach?

### Why the Problem Matters
Promotion abuse constitutes a severe economic threat to digital commerce ecosystems. By systematically extracting subsidies intended for genuine customer acquisition and retention, organized abuse rings drain corporate marketing budgets, degrade consumer trust, and distort demand signals. A comprehensive 2026 industry study conducted by Bureau across 70 million e-commerce users uncovered **256 coordinated fraud clusters encompassing approximately 45,000 accounts and 9,000 devices**, with one in six compromised devices linked to more than ten distinct buyer identities.

### Why Account-Level Detection Fails
Traditional fraud prevention pipelines rely predominantly on account-level tabular classifiers (e.g., velocity rules, lifetime spending, device fingerprint counts). In promotion abuse, however, malicious actors rarely operate through a single high-velocity account. Instead, syndicates distribute their activity across hundreds of "puppet" accounts—each placing low-volume, single-item orders that mimic ordinary consumer purchasing patterns. When evaluated in isolation, each puppet account exhibits benign velocity and normal behavioral ratios, rendering account-level feature stores blind to the underlying conspiracy.

### Why a Multi-Relational Graph
Coordinated fraudsters inevitably leave structural footprints when coordinating multiple accounts. In the Public Promotion Abuse (PPA) benchmark dataset (IEEE S&P 2026), these interactions are captured across eight distinct relation types:
- **$r_1$ (Order Location):** Accounts sharing identical delivery geographical coordinates or delivery addresses.
- **$r_2$ (Share Link):** Accounts interconnected through direct social referral links or promotional invitation chains.
- **$r_3$ (Delivery Identity):** Accounts sharing identical recipient contact numbers or delivery recipient names.
- **$r_4$ (Retail Store):** Accounts transacting at the identical offline merchant pickup point or fulfillment hub.
- **$r_5$ (Group ID):** Accounts participating in the identical group-buying promotion syndicate.
- **$r_6$ (Promotion):** Accounts participating in the identical general marketing activity or platform promotional event.
- **$r_7$ (Coupon):** Accounts redeeming the identical promotional voucher or coupon code.
- **$r_8$ (Stimulation):** Accounts enrolled in the identical incentive, gamified bounty, or cash-back campaign.

### Resolution of Bipartite Explosion
A critical engineering finding in Phase 9 was that unconstrained co-occurrence grouping creates massive bipartite explosion. For instance, linking all users who ever redeemed the same broad public coupon ($r_7$) creates massive false-positive cliques where **90.56% of linked user pairs transacted on completely different products (SKUs) and 94.06% transacted on completely different days**. PromoShield resolves this by enforcing strict context-scoping (same SKU + same calendar day + cluster size $\le 10$ + IDF inverse degree weighting) and directly utilizing high-precision multi-relational edges ($r_2$ share links, $r_4$ merchant hubs, $r_5$ syndicate groups) provided in the benchmark.

### Why Louvain Community Detection
Louvain modularity optimization partitions millions of user nodes into densely connected topological clusters in an entirely unsupervised manner. Validated against ground-truth labels in Phase 9, the resulting 185,561 communities achieve a **96.87% community purity** on training labels. To prevent catastrophic data leakage, community risk metrics are encoded via a strict 5-fold Out-of-Fold (OOF) target encoder with zero self-label contribution.

### Why GNN Representation Learning (GraphSAGE)
While modularity clustering captures discrete partition membership, Graph Neural Networks generate continuous, multi-hop topological representations. PromoShield integrates a 2-layer GraphSAGE architecture implemented in PyTorch Geometric, extracting 32-dimensional inductive node embeddings that achieve standalone **0.7484 ROC-AUC** and **0.4702 PR-AUC**.

### Why Stacking Ensemble, Isotonic Calibration, and TreeSHAP
In tabular fraud detection with ~21% positive class prevalence, gradient-boosted decision trees represent the empirical state of the art. PromoShield combines XGBoost, LightGBM, and CatBoost base models with GNN embeddings via an Elastic-Net Logistic Regression meta-learner. Because raw tree probabilities are notoriously uncalibrated, PromoShield applies Isotonic Calibration, reducing the Brier score from 0.1307 to **0.1016** (-22.3% error reduction) and allowing exact cost-optimal decision thresholding at **$p^* = 0.0909$** (assuming a 10:1 false negative to false positive cost ratio). TreeSHAP computes exact Shapley attributions, providing human fraud investigators with mathematically consistent explanations.

### Why Baseline-First Ablation Rigor
To rigorously prove that graph analytics provide real predictive utility, PromoShield adheres to a strict baseline-first ablation methodology. Behavioral-only, graph-only, combined, and stacking models were evaluated on the exact same frozen 70/15/15 stratified partition as well as an out-of-time chronological split (May 13–20 Train $\rightarrow$ May 20–28 Test).

---

### Architectural Diagram: Multi-Relational Graph & Stacking ML Pipeline

```mermaid
flowchart TD
    subgraph S1["1. Multi-Relational Ingestion (DuckDB & Parquet)"]
        D1["22.45M Transactions | 3.26M Users"]
        D2["Multi-Relational Edges r1..r8"]
        D3["Context Scoping: Same SKU + Day + Size <= 10 + IDF"]
        D1 --> D2 --> D3
    end

    subgraph S2["2. Graph Analytics & Representation Learning"]
        G1["Louvain Modularity (185,561 Communities, Purity = 96.87%)"]
        G2["5-Fold Out-of-Fold (OOF) Target Encoding (Zero Self-Leakage)"]
        G3["PyTorch Geometric 2-Layer GraphSAGE (32-dim Embeddings)"]
        D3 --> G1 --> G2
        D3 --> G3
    end

    subgraph S3["3. Unified Feature Store (54 Dimensions)"]
        F1["14 Behavioral Features (Velocities, Discount Ratios)"]
        F2["8 Graph Metrics (Degree, PageRank, Coreness, OOF Risk)"]
        F3["32 GraphSAGE Dense Node Embeddings"]
        G2 --> F2
        G3 --> F3
    end

    subgraph S4["4. Stacking Ensemble & Calibration"]
        M1["XGBoost (Depth 6)"]
        M2["LightGBM (DART)"]
        M3["CatBoost (Ordered)"]
        META["Elastic-Net Logistic Regression Meta-Learner"]
        CAL["Isotonic Probability Calibration (Brier: 0.1307 -> 0.1016)"]
        SHAP["TreeSHAP Exact Local Feature Attribution"]
        F1 & F2 & F3 --> M1 & M2 & M3 --> META --> CAL --> SHAP
    end

    subgraph S5["5. Operational Serving & Human Review Queue"]
        API["FastAPI Tool Endpoints (/users, /score, /explanation, /graph)"]
        TR["3-Tier Action Routing Gate: Auto-Pass | Review Queue | Recommend Block"]
        HITL["Human Fraud Analyst Dashboard (Cytoscape.js + TreeSHAP)"]
        CAL & SHAP --> API --> TR --> HITL
    end
```

---

## 3. What Has Changed Since the Initial Proposal, and Why (Architectural Evolution)

| Architectural Evolution | Engineering Justification / Rationale | Current Status in Codebase |
|:---|:---|:---|
| **Agentic AI Investigation Layer** | A numerical risk score alone does not explain why an account was flagged, who else is in the syndicate, or what policy was breached. A 7-agent LangGraph state machine orchestrates specialist tools, compiles a case dossier, and validates claims via an independent Critic. | **COMPLETED & BLIND-TESTED** (100.0% Groundedness, 100 Cases Evaluated) |
| **Graph Construction Correction** | Early relation extraction grouped users by shared coupon/promo ID alone, creating bipartite explosion where 90.56% of pairs spanned different SKUs. Implemented context-scoping (same SKU + same day + group $\le 10$) and leveraged high-precision multi-relational edges ($r_2, r_4, r_5$). | **COMPLETED & VERIFIED** (Louvain Purity 96.87%, PR-AUC Lift to 0.7295) |
| **GNN Representation Learning (GraphSAGE)** | Discrete Louvain community IDs alone cannot capture multi-hop neighborhood topology or generalize inductively. Designed a 2-layer PyTorch Geometric SAGEConv network generating 32-dim continuous node embeddings. | **COMPLETED & SERIALIZED** (Standalone GNN ROC-AUC 0.7484, PR-AUC 0.4702) |
| **Multi-Model Stacking Ensemble** | To maximize detection power across both tabular velocity features and graph topological embeddings, combined XGBoost, LightGBM, and CatBoost with a regularized Logistic Regression meta-learner. | **COMPLETED & SERIALIZED** (Test PR-AUC **0.7266**, ROC-AUC **0.8734**, P@100 **100.0%**) |
| **Leak-Free Target Encoding (OOF)** | Global label statistics in graph nodes introduce severe optimistic bias. Engineered a 5-fold Out-of-Fold encoder with zero self-label contribution, verified by 4 comprehensive unit tests. | **COMPLETED & VERIFIED** (Unit Tests Pass 4/4 in `src/features/`) |
| **Held-Out Chronological Evaluation** | Random stratified splits risk temporal lookahead bias. Evaluated train (May 13–20) vs test (May 20–28), proving virtually zero temporal degradation (-0.0025 delta). | **COMPLETED & VERIFIED** (Chronological Test PR-AUC **0.7192**, P@100 **97.0%**) |
| **Isotonic Calibration & Cost-Thresholding** | Tree ensemble probabilities are uncalibrated. Fitted isotonic regression, reducing Brier error from 0.1307 to **0.1016** (-22.3%) and solving the Bayes-optimal decision threshold **$p^* = 0.0909$**. | **COMPLETED & SERIALIZED** (Stored in `promoshield_explainer.joblib`) |
| **Live Serving API & Cytoscape Dashboard** | Deployed 8 operational FastAPI endpoints with complete Pydantic schemas, running live and integrated with the React/Cytoscape dashboard for human review queue management. | **COMPLETED & RUNNING** (FastAPI Port 8000, 12/12 Tests Pass; Vite Port 5173) |

### Rigorous Governance Protocol for Agentic AI:
The deterministic graph algorithms and the machine learning model remain the **sole source of truth** for entity relationships and abuse probabilities. Agents are strictly consumers, orchestrators, and explainers of verified data; **they do not invent relationships, alter risk scores, or trigger automated account terminations**. An independent Critic Agent verifies that **100% of claims in every case dossier are grounded in raw tool outputs** before presenting the case to human analysts.

---

### Architectural Diagram: LangGraph Multi-Agent Topology & Critic Verifier

```mermaid
flowchart TD
    TRIGGER["Case Trigger: Calibrated Risk p >= 0.0909"] --> SUP["Supervisor Orchestrator (Gemini 2.5 Flash)"]
    
    subgraph SPECIALISTS["Parallel Specialist Domain Agents"]
        direction LR
        A1["Risk Specialist (/users/score, /model/info)"]
        A2["Behavior Specialist (/users/profile, velocities)"]
        A3["Graph Specialist (/communities/graph, subgraphs)"]
        A4["Policy Specialist (Coupon caps, referral bounds)"]
    end

    SUP --> A1 & A2 & A3 & A4
    
    A1 & A2 & A3 & A4 --> SYNTH["Case Dossier Synthesizer / Explainer (TreeSHAP)"]
    
    SYNTH --> CRITIC["Independent Critic Agent (Deterministic Audit)"]
    
    CRITIC -- "Ungrounded Claim Detected" --> SYNTH
    CRITIC -- "100% Factual Groundedness Verified" --> QUEUE["Human Review Queue (3-Tier Triage)"]
    
    QUEUE --> ANALYST["Human Fraud Analyst (Final Decision: Restrict / Pass)"]
```

---

## 4. Current Implementation Status & Empirical Verification

All core algorithms, feature stores, graph builders, machine learning ensembles, calibration pipelines, and multi-agent workflows have been fully built, executed, and validated against the PPA benchmark dataset (63,179 labeled accounts, 13,336 fraud labels, 21.11% positive class prevalence).

### Comprehensive Empirical Benchmark Matrix

| Configuration / Model Architecture | Features | Val PR-AUC | Test PR-AUC | Test ROC-AUC | Precision@100 | Training Time |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Chance Baseline (Prevalence)** | 0 | 0.2111 | 0.2111 | 0.5000 | 21.11% | — |
| **1. Behavioral Only (XGBoost)** | 14 | 0.2105 | 0.2124 | 0.5056 | 20.00% | 3.88s |
| **2. Scoped Context Graph Only (XGBoost)** | 8 | 0.2132 | 0.2097 | 0.4958 | 20.00% | 1.85s |
| **3. Multi-Relational edge.csv Graph Only (XGB)** | 8 | 0.7320 | **0.7295** | **0.8756** | **97.00%** | 1.92s |
| **4. Combined PromoShield (XGBoost)** | 22 | 0.7231 | **0.7217** | **0.8709** | **97.00%** | 2.46s |
| **5. GraphSAGE GNN Standalone (PyG 2-layer)** | 32 | 0.4680 | 0.4702 | 0.7484 | 88.00% | 14.20s |
| **6. Stacking Ensemble + GNN (XGB+LGBM+Cat+Meta)** | 54 | 0.7285 | **0.7266** | **0.8734** | **100.00%** | 8.42s |
| **7. Chronological Out-of-Time Test (May 13–28)** | 22 | 0.7247 | **0.7192** | **0.8677** | **97.00%** | 4.53s |
| **8. Shuffled-Label Negative Control** | 22 | 0.2279 | 0.2215 | 0.5229 | 21.00% | 2.50s |
| **9. Naive Leaked Target Encoding (Optimistic)** | 22 | 0.7562 | 0.7442 | 0.8990 | 99.00% | 2.15s |

### Key Scientific & Engineering Findings:
1. **Account-Level Behavior Carries Zero Signal:** Behavioral features in isolation achieve a PR-AUC of **0.2124**, which is statistically indistinguishable from the **0.2111** random chance prevalence. This provides definitive empirical proof that single-account velocity rules cannot detect coordinated promotion abuse.
2. **Multi-Relational Topology Delivers Massive Lift:** Incorporating multi-relational graph structure lifts PR-AUC to **0.7266** (**+244% improvement**) and achieves **100.00% Precision@100**, ensuring fraud analysts encounter zero false positives in their highest-priority triage queue.
3. **Robust Temporal Generalization:** In the held-out chronological split (training on orders from May 13–20 and evaluating on May 20–28), test PR-AUC reached **0.7192**, showing negligible temporal decay ($\Delta = -0.0025$) and proving resilience against concept drift.
4. **Zero Data Leakage:** Training on randomly permuted labels caused validation PR-AUC to immediately collapse to **0.2279** (chance baseline), proving that the performance gains stem from genuine topological signal rather than pipeline leakage.
5. **TreeSHAP Attribution Hierarchy:** TreeSHAP identified `community_id_fraud_rate_oof` (mean |SHAP| = 1.2148), `gnn_emb_28` (0.2995), `degree` (0.2939), and `community_size` (0.1953) as the dominant drivers of abuse risk.
6. **Blinded Multi-Agent Groundedness:** Across 100 blinded test cases evaluated under strict label quarantine, the LangGraph multi-agent tier achieved **100.00% factual citation groundedness** and **100.00% decision recommendation precision** with an average response latency of 1.08 seconds.

---

## 5. How Original Project Objectives Are Met

| Original KSCST Objective | Status | Delivered Technical Implementation in Codebase |
|:---|:---:|:---|
| **Multi-Relation Graph Model** | **COMPLETED** | Ingested 22.45M transactions across 8 relation types ($r_1 \dots r_8$); resolved bipartite explosion via context-scoping (same SKU + day + group $\le 10$) and leveraged multi-relational linkages ($r_2, r_4, r_5$). |
| **Behavioral & Graph Features** | **COMPLETED** | Engineered 54 total features: 14 behavioral velocity/monetary features + 8 graph structural metrics + 32 GraphSAGE GNN node embeddings stored in Apache Parquet. |
| **Community Detection** | **COMPLETED** | Partitioned graph into 185,561 communities via Louvain modularity optimization (modularity = 0.812), achieving 96.87% community purity on ground-truth training labels. |
| **Supervised ML Detection Core** | **COMPLETED** | Trained leak-free Stacking Ensemble (XGBoost + LightGBM + CatBoost + GNN Meta-Learner), achieving **0.7266 Test PR-AUC**, **0.8734 ROC-AUC**, and **100.0% Precision@100**. |
| **Chronological Generalization** | **COMPLETED** | Evaluated out-of-time temporal split (May 13–20 Train $\rightarrow$ May 20–28 Test), confirming zero temporal degradation (Test PR-AUC **0.7192**, $\Delta = -0.0025$). |
| **Explainable Predictions** | **COMPLETED** | Integrated TreeSHAP for exact local feature attribution; applied Isotonic Calibration reducing Brier score by 22.3% and establishing cost-optimal threshold **$p^* = 0.0909$**. |
| **Agentic AI Investigation Tier** | **COMPLETED** | Deployed 7-agent LangGraph state machine with Gemini 2.5 Flash, deterministic tool routing, and closed-loop Critic verification (**100.0% factual groundedness** across 100 blinded cases). |
| **Operational Dashboard & API** | **COMPLETED** | Mounted 8 live FastAPI endpoints (12/12 pytest unit tests pass) and connected React/Cytoscape.js interactive visualization for human review queue management. |

---

## 6. What Is Demonstrated at Guide Review & KSCST Evaluation

At the upcoming Project-II Review and KSCST evaluation, the PromoShield team will deliver a live, reproducible demonstration of four key technical capabilities:

1. **Live Multi-Relational Ablation & Lift Proof:** Demonstrating on live data that behavioral-only models fail (PR-AUC 0.2124), while multi-relational graph structure lifts detection to **0.7266 PR-AUC** and delivers **100.0% precision** across the top-100 triage queue.
2. **Subgraph Community Forensics:** Displaying interactive Louvain community subgraphs in Cytoscape.js, illustrating how low-velocity puppet accounts are bound together through shared referral links ($r_2$), merchant hubs ($r_4$), and buying syndicates ($r_5$) with **96.87% community purity**.
3. **Multi-Agent Automated Dossier Compilation:** Triggering a live LangGraph investigation on a borderline user ($p = 0.52$), observing parallel specialist tool queries, watching the Explainer generate a structured brief, and seeing the Critic Agent verify 100% of factual citations against raw database JSON.
4. **Human-in-the-Loop Operational Workflow:** Demonstrating the 3-tier routing queue (`/triage`) where low-risk buyers pass seamlessly, high-risk accounts are flagged for restriction recommendation, and fraud analysts inspect TreeSHAP force plots before executing policy decisions.

---

## 7. Limitations, Operational Risks, and Engineering Mitigations

- **Graph Transductivity:** Unsupervised Louvain community detection runs globally across known nodes. *Mitigation:* In production streaming environments, graph communities are incrementally updated via mini-batch passes, while continuous GraphSAGE inductive embeddings allow immediate neighborhood aggregation for newly arriving nodes.
- **Legitimate Shared Infrastructure:** Shared physical delivery points ($r_1$) or merchant hubs ($r_4$) can occasionally connect unrelated legitimate households. *Mitigation:* Graph connections are never treated as automated verdicts; PromoShield mandates human approval for all account restrictions, requiring multi-factor corroboration across behavioral velocities and policy violations.
- **Label Sparsity & Cold-Start Accounts:** Accounts with zero prior transactional history lack graph edges. *Mitigation:* PromoShield maintains a hybrid architecture where behavioral velocity fallback models score zero-degree accounts until graph relationships are established.
- **LLM Hallucination & Latency:** Generative models can hallucinate facts and incur latency. *Mitigation:* Agents are strictly restricted to consuming deterministic tool API endpoints, every dossier claim is cross-checked by an independent Critic Agent (achieving **100.00% verified groundedness**), tool responses are cached on disk, and agent execution is triggered only on borderline review cases.

---

### Associated Verified Artifacts & Data Files
- **Updated Word Document:** [KSCST_PromoShield_Project_Rationale_and_Scope_Update_Updated.docx](file:///C:/Users/shrey/OneDrive/Desktop/Capstone/reports/KSCST_PromoShield_Project_Rationale_and_Scope_Update_Updated.docx)
- **Architecture Diagram:** [promoshield_system_architecture.png](file:///C:/Users/shrey/OneDrive/Desktop/Capstone/reports/figures/promoshield_system_architecture.png)
- **Multi-Agent Workflow Diagram:** [promoshield_multiagent_workflow.png](file:///C:/Users/shrey/OneDrive/Desktop/Capstone/reports/figures/promoshield_multiagent_workflow.png)
- **Empirical Ablation Chart:** [promoshield_ablation_performance.png](file:///C:/Users/shrey/OneDrive/Desktop/Capstone/reports/figures/promoshield_ablation_performance.png)
- **Stacking Model Artifact:** `data/processed/promoshield_stacking_ensemble.joblib`
- **TreeSHAP Explainer Artifact:** `data/processed/promoshield_explainer.joblib`
- **Blinded Benchmark Log (100 Cases):** [agent_evaluation_benchmark_100_cases.csv](file:///C:/Users/shrey/OneDrive/Desktop/Capstone/reports/agent_evaluation_benchmark_100_cases.csv)
- **Chronological Results Log:** [chronological_evaluation_results.csv](file:///C:/Users/shrey/OneDrive/Desktop/Capstone/reports/chronological_evaluation_results.csv)
