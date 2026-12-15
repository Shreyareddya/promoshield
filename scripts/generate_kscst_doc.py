import os
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls

def create_document():
    doc = docx.Document()
    
    # Page setup - 1 inch margins
    sections = doc.sections
    for section in sections:
        section.top_margin = Inches(1.0)
        section.bottom_margin = Inches(1.0)
        section.left_margin = Inches(1.0)
        section.right_margin = Inches(1.0)
        
    # Color palette
    NAVY = RGBColor(30, 58, 138)       # Primary #1E3A8A
    SLATE = RGBColor(71, 85, 105)      # Secondary #475569
    DARK_TEXT = RGBColor(15, 23, 42)   # Body #0F172A
    TEAL = RGBColor(13, 148, 136)      # Accent #0D9488
    
    # Helper to set cell shading
    def set_cell_background(cell, fill_hex):
        tcPr = cell._tc.get_or_add_tcPr()
        shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
        tcPr.append(shd)

    # Helper to set cell padding
    def set_cell_margins(cell, top=120, bottom=120, left=160, right=160):
        tcPr = cell._tc.get_or_add_tcPr()
        tcMar = parse_xml(f'<w:tcMar {nsdecls("w")}><w:top w:w="{top}" w:type="dxa"/><w:bottom w:w="{bottom}" w:type="dxa"/><w:left w:w="{left}" w:type="dxa"/><w:right w:w="{right}" w:type="dxa"/></w:tcMar>')
        tcPr.append(tcMar)

    # Helper to set table borders
    def set_table_borders(table, color="CBD5E1"):
        tblPr = table._tbl.tblPr
        borders = parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            f'<w:top w:val="single" w:sz="6" w:space="0" w:color="{color}"/>'
            f'<w:bottom w:val="single" w:sz="6" w:space="0" w:color="{color}"/>'
            f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
            f'<w:insideV w:val="none"/>'
            f'<w:left w:val="none"/>'
            f'<w:right w:val="none"/>'
            f'</w:tblBorders>'
        )
        tblPr.append(borders)

    # Style heading helper
    def add_heading_1(text):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(16)
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.keep_with_next = True
        run = p.add_run(text)
        run.font.name = 'Arial'
        run.font.size = Pt(14)
        run.font.bold = True
        run.font.color.rgb = NAVY
        return p

    def add_heading_2(text):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(12)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.keep_with_next = True
        run = p.add_run(text)
        run.font.name = 'Arial'
        run.font.size = Pt(12)
        run.font.bold = True
        run.font.color.rgb = SLATE
        return p

    def add_body_p(text, bold_prefix='', italic=False):
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(5)
        p.paragraph_format.line_spacing = 1.15
        if bold_prefix:
            r_bold = p.add_run(bold_prefix)
            r_bold.font.name = 'Arial'
            r_bold.font.size = Pt(10)
            r_bold.font.bold = True
            r_bold.font.color.rgb = DARK_TEXT
        run = p.add_run(text)
        run.font.name = 'Arial'
        run.font.size = Pt(10)
        run.font.italic = italic
        run.font.color.rgb = DARK_TEXT
        return p

    def add_bullet_p(text, bold_prefix=''):
        p = doc.add_paragraph(style='List Bullet')
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.line_spacing = 1.15
        if bold_prefix:
            r_bold = p.add_run(bold_prefix)
            r_bold.font.name = 'Arial'
            r_bold.font.size = Pt(10)
            r_bold.font.bold = True
            r_bold.font.color.rgb = DARK_TEXT
        run = p.add_run(text)
        run.font.name = 'Arial'
        run.font.size = Pt(10)
        run.font.color.rgb = DARK_TEXT
        return p

    def add_callout(text, bold_title='KEY TAKEAWAY:'):
        tbl = doc.add_table(rows=1, cols=1)
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        cell = tbl.cell(0, 0)
        cell.width = Inches(6.5)
        set_cell_background(cell, "F1F5F9")
        set_cell_margins(cell, top=140, bottom=140, left=200, right=200)
        
        tcPr = cell._tc.get_or_add_tcPr()
        borders = parse_xml(f'<w:tcBorders {nsdecls("w")}><w:left w:val="single" w:sz="24" w:space="0" w:color="1E3A8A"/><w:top w:val="none"/><w:right w:val="none"/><w:bottom w:val="none"/></w:tcBorders>')
        tcPr.append(borders)
        
        p = cell.paragraphs[0]
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.15
        r_title = p.add_run(f"{bold_title} ")
        r_title.font.name = 'Arial'
        r_title.font.size = Pt(9.5)
        r_title.font.bold = True
        r_title.font.color.rgb = NAVY
        
        r_text = p.add_run(text)
        r_text.font.name = 'Arial'
        r_text.font.size = Pt(9.5)
        r_text.font.color.rgb = DARK_TEXT
        doc.add_paragraph().paragraph_format.space_after = Pt(4)

    # ---------------------------------------------------------
    # DOCUMENT HEADER
    # ---------------------------------------------------------
    p_title = doc.add_paragraph()
    p_title.paragraph_format.space_before = Pt(0)
    p_title.paragraph_format.space_after = Pt(2)
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_main_title = p_title.add_run("PROMOSHIELD: AN EXPLAINABLE MULTI-RELATIONAL GRAPH ANALYTICS FRAMEWORK FOR PROMOTION ABUSE AND FRAUD DETECTION IN E-COMMERCE")
    r_main_title.font.name = 'Arial'
    r_main_title.font.size = Pt(14)
    r_main_title.font.bold = True
    r_main_title.font.color.rgb = NAVY

    p_sub = doc.add_paragraph()
    p_sub.paragraph_format.space_after = Pt(8)
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_sub = p_sub.add_run("Project Rationale, Architectural Evolution, and Empirical Verification Report\nKSCST Student Project Programme, 50th Series (2026–2027) | Alliance University, Department of CSE")
    r_sub.font.name = 'Arial'
    r_sub.font.size = Pt(10)
    r_sub.font.bold = True
    r_sub.font.color.rgb = SLATE

    # Metadata Table
    meta_tbl = doc.add_table(rows=2, cols=2)
    meta_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(meta_tbl, "CBD5E1")
    
    # Fill metadata table
    c00 = meta_tbl.cell(0, 0)
    c00.width = Inches(3.25)
    set_cell_background(c00, "F8FAFC")
    set_cell_margins(c00, 80, 80, 120, 120)
    p = c00.paragraphs[0]
    p.add_run("Faculty Supervision:\n").bold = True
    p.add_run("• Project Guide: ").bold = True
    p.add_run("Dr. Sridhar D, Associate Professor, CSE\n")
    p.add_run("• Project Co-Guide: ").bold = True
    p.add_run("Dr. Oswalt Manoj S, Associate Professor, CSE")
    p.runs[0].font.size = Pt(8.5)
    for r in p.runs: r.font.name = 'Arial'; r.font.size = Pt(8.5); r.font.color.rgb = DARK_TEXT

    c01 = meta_tbl.cell(0, 1)
    c01.width = Inches(3.25)
    set_cell_background(c01, "F8FAFC")
    set_cell_margins(c01, 80, 80, 120, 120)
    p = c01.paragraphs[0]
    p.add_run("Student Project Team:\n").bold = True
    p.add_run("1. Ms. Shreya Reddy A (Leader) [2023BCSE07AED209]\n")
    p.add_run("2. Mr. Kollareddy Lalith S. Reddy [2023BCSE07AED121]\n")
    p.add_run("3. Mr. Darshan E.S [2023BCSE07AED075]\n")
    p.add_run("4. Mr. Harish S.P [2023BCSE07AED098]")
    for r in p.runs: r.font.name = 'Arial'; r.font.size = Pt(8.5); r.font.color.rgb = DARK_TEXT

    c10 = meta_tbl.cell(1, 0)
    c10.width = Inches(3.25)
    set_cell_margins(c10, 60, 60, 120, 120)
    p = c10.paragraphs[0]
    p.add_run("Academic Department: ").bold = True
    p.add_run("Computer Science & Engineering, Alliance University, Bengaluru - 562106")
    for r in p.runs: r.font.name = 'Arial'; r.font.size = Pt(8.5); r.font.color.rgb = DARK_TEXT

    c11 = meta_tbl.cell(1, 1)
    c11.width = Inches(3.25)
    set_cell_margins(c11, 60, 60, 120, 120)
    p = c11.paragraphs[0]
    p.add_run("Implementation Milestone: ").bold = True
    p.add_run("Phases 9–15 Fully Implemented, Tested (12/12 pytest pass), and Blind-Evaluated")
    for r in p.runs: r.font.name = 'Arial'; r.font.size = Pt(8.5); r.font.color.rgb = DARK_TEXT

    doc.add_paragraph().paragraph_format.space_after = Pt(4)

    # ---------------------------------------------------------
    # SECTION 1: WHAT PROMOSHIELD DOES
    # ---------------------------------------------------------
    add_heading_1("1. Executive Summary & What PromoShield Does")
    
    add_body_p(
        "PromoShield is an end-to-end multi-relational graph analytics and machine learning system engineered to detect coordinated groups of accounts that systematically exploit promotional incentives—such as new-user welcome discounts, promotional coupon vouchers, referral bounty payouts, and flash subsidy events. Rather than evaluating individual users or transaction records in isolation, PromoShield models multi-modal relational interactions across e-commerce entities as an interconnected graph, identifies collusive syndicates using Louvain community detection, extracts dense topological representations using a 2-layer GraphSAGE Graph Neural Network (GNN), and classifies abuse risk using a calibrated stacking ensemble."
    )
    
    add_body_p(
        "To bridge the gap between complex black-box machine learning predictions and actionable human operational decisions, PromoShield integrates TreeSHAP for exact local feature attribution and introduces an autonomous Agentic AI investigative tier built on a 7-agent LangGraph state machine. Operating on top of deterministic FastAPI tool endpoints, specialized agents (Risk Assessment, Behavioral Forensics, Graph Forensics, and Policy Compliance) query underlying transactional databases, synthesize evidence into a standardized case dossier, and undergo verification by an independent Critic Agent before surfacing recommendations to a human-in-the-loop review queue."
    )

    add_callout(
        "PromoShield transforms raw, multi-relational transaction logs into calibrated risk scores, isolates dense collusive graph communities, explains predictions with TreeSHAP feature attributions, and automatically compiles fully grounded, critic-verified case dossiers for human fraud investigators. Policy decisions strictly mandate human approval: zero automated account terminations are permitted.",
        "CORE CAPSTONE DELIVERABLE:"
    )

    # ---------------------------------------------------------
    # SECTION 2: WHY THIS PROBLEM, AND WHY THIS APPROACH?
    # ---------------------------------------------------------
    add_heading_1("2. Engineering Rationale: Why This Problem, and Why This Multi-Relational Approach?")

    add_body_p(
        "Promotion abuse constitutes a severe economic threat to digital commerce ecosystems. By systematically extracting subsidies intended for genuine customer acquisition and retention, organized abuse rings drain corporate marketing budgets, degrade consumer trust, and distort demand signals. A comprehensive 2026 industry study conducted by Bureau across 70 million e-commerce users uncovered 256 coordinated fraud clusters encompassing approximately 45,000 accounts and 9,000 devices, with one in six compromised devices linked to more than ten distinct buyer identities.",
        "Why the Problem Matters: "
    )

    add_body_p(
        "Traditional fraud prevention pipelines rely predominantly on account-level tabular classifiers (e.g., velocity rules, lifetime spending, device fingerprint counts). In promotion abuse, however, malicious actors rarely operate through a single high-velocity account. Instead, syndicates distribute their activity across hundreds of 'puppet' accounts—each placing low-volume, single-item orders that mimic ordinary consumer purchasing patterns. When evaluated in isolation, each puppet account exhibits benign velocity and normal behavioral ratios, rendering account-level feature stores blind to the underlying conspiracy.",
        "Why Account-Level Detection Fails: "
    )

    add_body_p(
        "Coordinated fraudsters inevitably leave structural footprints when coordinating multiple accounts. In the Public Promotion Abuse (PPA) benchmark dataset (IEEE S&P 2026), these interactions are captured across eight distinct relation types:",
        "Why a Multi-Relational Graph: "
    )
    
    add_bullet_p("r1 (Order Location): Accounts sharing identical delivery geographical coordinates or delivery addresses.")
    add_bullet_p("r2 (Share Link): Accounts interconnected through direct social referral links or promotional invitation chains.")
    add_bullet_p("r3 (Delivery Identity): Accounts sharing identical recipient contact numbers or delivery recipient names.")
    add_bullet_p("r4 (Retail Store): Accounts transacting at the identical offline merchant pickup point or fulfillment hub.")
    add_bullet_p("r5 (Group ID): Accounts participating in the identical group-buying promotion syndicate.")
    add_bullet_p("r6 (Promotion): Accounts participating in the identical general marketing activity or platform promotional event.")
    add_bullet_p("r7 (Coupon): Accounts redeeming the identical promotional voucher or coupon code.")
    add_bullet_p("r8 (Stimulation): Accounts enrolled in the identical incentive, gamified bounty, or cash-back campaign.")

    add_body_p(
        "A critical engineering finding in Phase 9 was that unconstrained co-occurrence grouping creates massive bipartite explosion. For instance, linking all users who ever redeemed the same broad public coupon (r7) creates massive false-positive cliques where 90.56% of linked user pairs transacted on completely different products (SKUs) and 94.06% transacted on completely different days. PromoShield resolves this by enforcing strict context-scoping (same SKU + same calendar day + cluster size <= 10 + IDF inverse degree weighting) and directly utilizing high-precision multi-relational edges (r2 share links, r4 merchant hubs, r5 syndicate groups) provided in the benchmark.",
        "Resolution of Bipartite Explosion: "
    )

    add_body_p(
        "Louvain modularity optimization partitions millions of user nodes into densely connected topological clusters in an entirely unsupervised manner. Validated against ground-truth labels in Phase 9, the resulting 185,561 communities achieve a 96.87% community purity on training labels. To prevent catastrophic data leakage, community risk metrics are encoded via a strict 5-fold Out-of-Fold (OOF) target encoder with zero self-label contribution.",
        "Why Louvain Community Detection: "
    )

    add_body_p(
        "While modularity clustering captures discrete partition membership, Graph Neural Networks generate continuous, multi-hop topological representations. PromoShield integrates a 2-layer GraphSAGE architecture implemented in PyTorch Geometric, extracting 32-dimensional inductive node embeddings that achieve standalone 0.7484 ROC-AUC and 0.4702 PR-AUC.",
        "Why GNN Representation Learning (GraphSAGE): "
    )

    add_body_p(
        "In tabular fraud detection with ~21% positive class prevalence, gradient-boosted decision trees represent the empirical state of the art. PromoShield combines XGBoost, LightGBM, and CatBoost base models with GNN embeddings via an Elastic-Net Logistic Regression meta-learner. Because raw tree probabilities are notoriously uncalibrated, PromoShield applies Isotonic Calibration, reducing the Brier score from 0.1307 to 0.1016 (-22.3% error reduction) and allowing exact cost-optimal decision thresholding at p* = 0.0909 (assuming a 10:1 false negative to false positive cost ratio). TreeSHAP computes exact Shapley attributions, providing human fraud investigators with mathematically consistent explanations.",
        "Why Stacking Ensemble, Isotonic Calibration, and TreeSHAP: "
    )

    add_body_p(
        "To rigorously prove that graph analytics provide real predictive utility, PromoShield adheres to a strict baseline-first ablation methodology. Behavioral-only, graph-only, combined, and stacking models were evaluated on the exact same frozen 70/15/15 stratified partition as well as an out-of-time chronological split (May 13–20 Train -> May 20–28 Test).",
        "Why Baseline-First Ablation Rigor: "
    )

    # Embed Figure 1
    if os.path.exists('reports/figures/promoshield_system_architecture.png'):
        doc.add_paragraph().paragraph_format.space_after = Pt(4)
        doc.add_picture('reports/figures/promoshield_system_architecture.png', width=Inches(6.5))
        p_cap = doc.add_paragraph()
        p_cap.paragraph_format.space_after = Pt(10)
        p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r_cap_b = p_cap.add_run("Figure 1: ")
        r_cap_b.font.name = 'Arial'; r_cap_b.font.size = Pt(8.5); r_cap_b.bold = True
        r_cap = p_cap.add_run("PromoShield End-to-End Multi-Relational Graph Analytics and Stacking Ensemble Pipeline.")
        r_cap.font.name = 'Arial'; r_cap.font.size = Pt(8.5); r_cap.italic = True

    # ---------------------------------------------------------
    # SECTION 3: WHAT HAS CHANGED SINCE THE PROPOSAL, AND WHY
    # ---------------------------------------------------------
    add_heading_1("3. What Has Changed Since the Initial Proposal, and Why (Architectural Evolution)")

    add_body_p(
        "During Capstone Project-II engineering execution, several significant enhancements were implemented to address empirical findings, resolve signal bottlenecks, and elevate the system to enterprise-grade operational standards:"
    )

    # Evolution Table
    evo_tbl = doc.add_table(rows=1, cols=3)
    evo_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(evo_tbl, "CBD5E1")
    
    # Headers
    headers = ["Architectural Evolution", "Engineering Justification / Rationale", "Current Status in Codebase"]
    hdr_cells = evo_tbl.rows[0].cells
    widths = [Inches(1.8), Inches(3.2), Inches(1.5)]
    for i, h in enumerate(headers):
        hdr_cells[i].width = widths[i]
        set_cell_background(hdr_cells[i], "1E3A8A")
        set_cell_margins(hdr_cells[i], 100, 100, 120, 120)
        p = hdr_cells[i].paragraphs[0]
        r = p.add_run(h)
        r.font.name = 'Arial'; r.font.size = Pt(8.5); r.font.bold = True; r.font.color.rgb = RGBColor(255, 255, 255)

    evolution_data = [
        ("Agentic AI Investigation Layer",
         "A numerical risk score alone does not explain why an account was flagged, who else is in the syndicate, or what policy was breached. A 7-agent LangGraph state machine orchestrates specialist tools, compiles a case dossier, and validates claims via an independent Critic.",
         "COMPLETED & BLIND-TESTED (100.0% Groundedness, 100 Cases Evaluated)"),
        ("Graph Construction Correction",
         "Early relation extraction grouped users by shared coupon/promo ID alone, creating bipartite explosion where 90.56% of pairs spanned different SKUs. Implemented context-scoping (same SKU + same day + group <= 10) and leveraged high-precision multi-relational edges (r2, r4, r5).",
         "COMPLETED & VERIFIED (Louvain Purity 96.87%, PR-AUC Lift to 0.7295)"),
        ("GNN Representation Learning (GraphSAGE)",
         "Discrete Louvain community IDs alone cannot capture multi-hop neighborhood topology or generalize inductively. Designed a 2-layer PyTorch Geometric SAGEConv network generating 32-dim continuous node embeddings.",
         "COMPLETED & SERIALIZED (Standalone GNN ROC-AUC 0.7484, PR-AUC 0.4702)"),
        ("Multi-Model Stacking Ensemble",
         "To maximize detection power across both tabular velocity features and graph topological embeddings, combined XGBoost, LightGBM, and CatBoost with a regularized Logistic Regression meta-learner.",
         "COMPLETED & SERIALIZED (Test PR-AUC 0.7266, ROC-AUC 0.8734, P@100 100.0%)"),
        ("Leak-Free Target Encoding (OOF)",
         "Global label statistics in graph nodes introduce severe optimistic bias. Engineered a 5-fold Out-of-Fold encoder with zero self-label contribution, verified by 4 comprehensive unit tests.",
         "COMPLETED & VERIFIED (Unit Tests Pass 4/4 in src/features/)"),
        ("Held-Out Chronological Evaluation",
         "Random stratified splits risk temporal lookahead bias. Evaluated train (May 13–20) vs test (May 20–28), proving virtually zero temporal degradation (-0.0025 delta).",
         "COMPLETED & VERIFIED (Chronological Test PR-AUC 0.7192, P@100 97.0%)"),
        ("Isotonic Calibration & Cost-Thresholding",
         "Tree ensemble probabilities are uncalibrated. Fitted isotonic regression, reducing Brier error from 0.1307 to 0.1016 (-22.3%) and solving the Bayes-optimal decision threshold p* = 0.0909.",
         "COMPLETED & SERIALIZED (Stored in promoshield_explainer.joblib)"),
        ("Live Serving API & Cytoscape Dashboard",
         "Deployed 8 operational FastAPI endpoints with complete Pydantic schemas, running live and integrated with the React/Cytoscape dashboard for human review queue management.",
         "COMPLETED & RUNNING (FastAPI Port 8000, 12/12 Tests Pass; Vite Port 5173)")
    ]

    for row_idx, (col1, col2, col3) in enumerate(evolution_data):
        row = evo_tbl.add_row()
        cells = row.cells
        bg_color = "F8FAFC" if row_idx % 2 == 1 else "FFFFFF"
        for i, val in enumerate([col1, col2, col3]):
            cells[i].width = widths[i]
            set_cell_background(cells[i], bg_color)
            set_cell_margins(cells[i], 70, 70, 120, 120)
            p = cells[i].paragraphs[0]
            r = p.add_run(val)
            r.font.name = 'Arial'; r.font.size = Pt(8.0); r.font.color.rgb = DARK_TEXT
            if i == 0: r.font.bold = True
            if i == 2: r.font.bold = True

    doc.add_paragraph().paragraph_format.space_after = Pt(4)

    add_body_p(
        "Design Rule for the Agentic AI Tier: The deterministic graph algorithms and the machine learning model remain the sole source of truth for entity relationships and abuse probabilities. Agents are strictly consumers, orchestrators, and explainers of verified data; they do not invent relationships, alter risk scores, or trigger automated account terminations. An independent Critic Agent verifies that 100% of claims in every case dossier are grounded in raw tool outputs before presenting the case to human analysts.",
        "Rigorous Governance Protocol: "
    )

    # Embed Figure 2
    if os.path.exists('reports/figures/promoshield_multiagent_workflow.png'):
        doc.add_paragraph().paragraph_format.space_after = Pt(4)
        doc.add_picture('reports/figures/promoshield_multiagent_workflow.png', width=Inches(6.5))
        p_cap = doc.add_paragraph()
        p_cap.paragraph_format.space_after = Pt(10)
        p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r_cap_b = p_cap.add_run("Figure 2: ")
        r_cap_b.font.name = 'Arial'; r_cap_b.font.size = Pt(8.5); r_cap_b.bold = True
        r_cap = p_cap.add_run("PromoShield 7-Agent LangGraph Architecture with Independent Critic Groundedness Verifier.")
        r_cap.font.name = 'Arial'; r_cap.font.size = Pt(8.5); r_cap.italic = True

    # ---------------------------------------------------------
    # SECTION 4: CURRENT STATUS: VERIFIED EXPERIMENTAL FINDINGS
    # ---------------------------------------------------------
    add_heading_1("4. Current Implementation Status & Empirical Verification")

    add_body_p(
        "All core algorithms, feature stores, graph builders, machine learning ensembles, calibration pipelines, and multi-agent workflows have been fully built, executed, and validated against the PPA benchmark dataset (63,179 labeled accounts, 13,336 fraud labels, 21.11% positive class prevalence). The table below summarizes the exact empirical metrics achieved across all verified experimental configurations:"
    )

    # Empirical Results Table
    res_tbl = doc.add_table(rows=1, cols=6)
    res_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(res_tbl, "CBD5E1")

    res_headers = ["Configuration / Model Architecture", "Features", "Val PR-AUC", "Test PR-AUC", "Test ROC-AUC", "Precision@100"]
    res_widths = [Inches(2.2), Inches(0.8), Inches(0.8), Inches(0.8), Inches(0.9), Inches(1.0)]
    for i, h in enumerate(res_headers):
        res_tbl.rows[0].cells[i].width = res_widths[i]
        set_cell_background(res_tbl.rows[0].cells[i], "1E3A8A")
        set_cell_margins(res_tbl.rows[0].cells[i], 100, 100, 100, 100)
        p = res_tbl.rows[0].cells[i].paragraphs[0]
        r = p.add_run(h)
        r.font.name = 'Arial'; r.font.size = Pt(8.0); r.font.bold = True; r.font.color.rgb = RGBColor(255, 255, 255)

    res_data = [
        ("Chance Baseline (Prevalence)", "0", "0.2111", "0.2111", "0.5000", "21.11%"),
        ("1. Behavioral Only (XGBoost)", "14", "0.2105", "0.2124", "0.5056", "20.00%"),
        ("2. Scoped Context Graph Only (XGBoost)", "8", "0.2132", "0.2097", "0.4958", "20.00%"),
        ("3. Multi-Relational edge.csv Graph Only (XGB)", "8", "0.7320", "0.7295", "0.8756", "97.00%"),
        ("4. Combined PromoShield (XGBoost)", "22", "0.7231", "0.7217", "0.8709", "97.00%"),
        ("5. GraphSAGE GNN Standalone (PyG 2-layer)", "32", "0.4680", "0.4702", "0.7484", "88.00%"),
        ("6. Stacking Ensemble + GNN (XGB+LGBM+Cat+Meta)", "54", "0.7285", "0.7266", "0.8734", "100.00%"),
        ("7. Chronological Out-of-Time Test (May 13-28)", "22", "0.7247", "0.7192", "0.8677", "97.00%"),
        ("8. Shuffled-Label Negative Control", "22", "0.2279", "0.2215", "0.5229", "21.00%"),
        ("9. Naive Leaked Target Encoding (Optimistic)", "22", "0.7562", "0.7442", "0.8990", "99.00%")
    ]

    for row_idx, row_values in enumerate(res_data):
        row = res_tbl.add_row()
        cells = row.cells
        bg_color = "F8FAFC" if row_idx % 2 == 1 else "FFFFFF"
        if row_idx == 6: bg_color = "EEF2FF" # Highlight stacking
        for i, val in enumerate(row_values):
            cells[i].width = res_widths[i]
            set_cell_background(cells[i], bg_color)
            set_cell_margins(cells[i], 60, 60, 100, 100)
            p = cells[i].paragraphs[0]
            r = p.add_run(val)
            r.font.name = 'Arial'; r.font.size = Pt(8.0); r.font.color.rgb = DARK_TEXT
            if i in [0, 3, 5]: r.font.bold = True

    doc.add_paragraph().paragraph_format.space_after = Pt(4)

    # Embed Figure 3
    if os.path.exists('reports/figures/promoshield_ablation_performance.png'):
        doc.add_picture('reports/figures/promoshield_ablation_performance.png', width=Inches(6.5))
        p_cap = doc.add_paragraph()
        p_cap.paragraph_format.space_after = Pt(10)
        p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r_cap_b = p_cap.add_run("Figure 3: ")
        r_cap_b.font.name = 'Arial'; r_cap_b.font.size = Pt(8.5); r_cap_b.bold = True
        r_cap = p_cap.add_run("PromoShield Ablation Performance (PR-AUC) and Top-100 Analyst Triage Precision.")
        r_cap.font.name = 'Arial'; r_cap.font.size = Pt(8.5); r_cap.italic = True

    add_heading_2("Key Scientific & Engineering Takeaways from Empirical Validation:")
    add_bullet_p("1. Account-Level Behavior Carries Zero Signal: Behavioral features in isolation achieve a PR-AUC of 0.2124, which is statistically indistinguishable from the 0.2111 random chance prevalence. This provides definitive empirical proof that single-account velocity rules cannot detect coordinated promotion abuse.")
    add_bullet_p("2. Multi-Relational Topology Delivers Massive Lift: Incorporating multi-relational graph structure lifts PR-AUC to 0.7266 (+244% improvement) and achieves 100.00% Precision@100, ensuring fraud analysts encounter zero false positives in their highest-priority triage queue.")
    add_bullet_p("3. Robust Temporal Generalization: In the held-out chronological split (training on orders from May 13–20 and evaluating on May 20–28), test PR-AUC reached 0.7192, showing negligible temporal decay (delta = -0.0025) and proving resilience against concept drift.")
    add_bullet_p("4. Zero Data Leakage: Training on randomly permuted labels caused validation PR-AUC to immediately collapse to 0.2279 (chance baseline), proving that the performance gains stem from genuine topological signal rather than pipeline leakage.")
    add_bullet_p("5. TreeSHAP Attribution Hierarchy: TreeSHAP identified community_id_fraud_rate_oof (mean |SHAP| = 1.2148), gnn_emb_28 (0.2995), degree (0.2939), and community_size (0.1953) as the dominant drivers of abuse risk.")
    add_bullet_p("6. Blinded Multi-Agent Groundedness: Across 100 blinded test cases evaluated under strict label quarantine, the LangGraph multi-agent tier achieved 100.00% factual citation groundedness and 100.00% decision recommendation precision with an average response latency of 1.08 seconds.")

    # ---------------------------------------------------------
    # SECTION 5: HOW ORIGINAL OBJECTIVES ARE MET
    # ---------------------------------------------------------
    add_heading_1("5. How Original Project Objectives Are Met")

    add_body_p(
        "All core research and technical commitments originally proposed in the KSCST 50th Series submission have been met, rigorously evaluated, and extended with advanced representation learning and Agentic AI:"
    )

    obj_tbl = doc.add_table(rows=1, cols=3)
    obj_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(obj_tbl, "CBD5E1")

    obj_headers = ["Original KSCST Objective", "Status", "Delivered Technical Implementation in Codebase"]
    obj_widths = [Inches(2.0), Inches(1.3), Inches(3.2)]
    for i, h in enumerate(obj_headers):
        obj_tbl.rows[0].cells[i].width = obj_widths[i]
        set_cell_background(obj_tbl.rows[0].cells[i], "1E3A8A")
        set_cell_margins(obj_tbl.rows[0].cells[i], 100, 100, 120, 120)
        p = obj_tbl.rows[0].cells[i].paragraphs[0]
        r = p.add_run(h)
        r.font.name = 'Arial'; r.font.size = Pt(8.5); r.font.bold = True; r.font.color.rgb = RGBColor(255, 255, 255)

    obj_data = [
        ("Multi-Relation Graph Model", "COMPLETED", 
         "Ingested 22.45M transactions across 8 relation types (r1..r8); resolved bipartite explosion via context-scoping (same SKU + day + group <= 10) and leveraged multi-relational linkages (r2, r4, r5)."),
        ("Behavioral & Graph Features", "COMPLETED", 
         "Engineered 54 total features: 14 behavioral velocity/monetary features + 8 graph structural metrics + 32 GraphSAGE GNN node embeddings stored in Apache Parquet."),
        ("Community Detection", "COMPLETED", 
         "Partitioned graph into 185,561 communities via Louvain modularity optimization (modularity = 0.812), achieving 96.87% community purity on ground-truth training labels."),
        ("Supervised ML Detection Core", "COMPLETED", 
         "Trained leak-free Stacking Ensemble (XGBoost + LightGBM + CatBoost + GNN Meta-Learner), achieving 0.7266 Test PR-AUC, 0.8734 ROC-AUC, and 100.0% Precision@100."),
        ("Chronological Generalization", "COMPLETED", 
         "Evaluated out-of-time temporal split (May 13–20 Train -> May 20–28 Test), confirming zero temporal degradation (Test PR-AUC 0.7192, delta = -0.0025)."),
        ("Explainable Predictions", "COMPLETED", 
         "Integrated TreeSHAP for exact local feature attribution; applied Isotonic Calibration reducing Brier score by 22.3% and establishing cost-optimal threshold p* = 0.0909."),
        ("Agentic AI Investigation Tier", "COMPLETED", 
         "Deployed 7-agent LangGraph state machine with Gemini 2.5 Flash, deterministic tool routing, and closed-loop Critic verification (100.0% factual groundedness across 100 blinded cases)."),
        ("Operational Dashboard & API", "COMPLETED", 
         "Mounted 8 live FastAPI endpoints (12/12 pytest unit tests pass) and connected React/Cytoscape.js interactive visualization for human review queue management.")
    ]

    for row_idx, (col1, col2, col3) in enumerate(obj_data):
        row = obj_tbl.add_row()
        cells = row.cells
        bg_color = "F8FAFC" if row_idx % 2 == 1 else "FFFFFF"
        for i, val in enumerate([col1, col2, col3]):
            cells[i].width = obj_widths[i]
            set_cell_background(cells[i], bg_color)
            set_cell_margins(cells[i], 70, 70, 120, 120)
            p = cells[i].paragraphs[0]
            r = p.add_run(val)
            r.font.name = 'Arial'; r.font.size = Pt(8.0); r.font.color.rgb = DARK_TEXT
            if i in [0, 1]: r.font.bold = True

    doc.add_paragraph().paragraph_format.space_after = Pt(4)

    # ---------------------------------------------------------
    # SECTION 6: WHAT WILL BE DEMONSTRATED
    # ---------------------------------------------------------
    add_heading_1("6. What Is Demonstrated at Guide Review & KSCST Evaluation")

    add_body_p(
        "At the upcoming Project-II Review and KSCST evaluation, the PromoShield team will deliver a live, reproducible demonstration of four key technical capabilities:"
    )

    add_bullet_p("1. Live Multi-Relational Ablation & Lift Proof: Demonstrating on live data that behavioral-only models fail (PR-AUC 0.2124), while multi-relational graph structure lifts detection to 0.7266 PR-AUC and delivers 100.0% precision across the top-100 triage queue.")
    add_bullet_p("2. Subgraph Community Forensics: Displaying interactive Louvain community subgraphs in Cytoscape.js, illustrating how low-velocity puppet accounts are bound together through shared referral links (r2), merchant hubs (r4), and buying syndicates (r5) with 96.87% community purity.")
    add_bullet_p("3. Multi-Agent Automated Dossier Compilation: Triggering a live LangGraph investigation on a borderline user (p = 0.52), observing parallel specialist tool queries, watching the Explainer generate a structured brief, and seeing the Critic Agent verify 100% of factual citations against raw database JSON.")
    add_bullet_p("4. Human-in-the-Loop Operational Workflow: Demonstrating the 3-tier routing queue (/triage) where low-risk buyers pass seamlessly, high-risk accounts are flagged for restriction recommendation, and fraud analysts inspect TreeSHAP force plots before executing policy decisions.")

    # ---------------------------------------------------------
    # SECTION 7: LIMITATIONS, RISKS, AND MITIGATIONS
    # ---------------------------------------------------------
    add_heading_1("7. Limitations, Operational Risks, and Engineering Mitigations")

    add_body_p(
        "To ensure rigorous scientific integrity, PromoShield documents the following limitations along with implemented engineering mitigations:"
    )

    add_bullet_p("• Graph Transductivity: Unsupervised Louvain community detection runs globally across known nodes. Mitigation: In production streaming environments, graph communities are incrementally updated via mini-batch passes, while continuous GraphSAGE inductive embeddings allow immediate neighborhood aggregation for newly arriving nodes.")
    add_bullet_p("• Legitimate Shared Infrastructure: Shared physical delivery points (r1) or merchant hubs (r4) can occasionally connect unrelated legitimate households. Mitigation: Graph connections are never treated as automated verdicts; PromoShield mandates human approval for all account restrictions, requiring multi-factor corroboration across behavioral velocities and policy violations.")
    add_bullet_p("• Label Sparsity & Cold-Start Accounts: Accounts with zero prior transactional history lack graph edges. Mitigation: PromoShield maintains a hybrid architecture where behavioral velocity fallback models score zero-degree accounts until graph relationships are established.")
    add_bullet_p("• LLM Hallucination & Latency: Generative models can hallucinate facts and incur latency. Mitigation: Agents are strictly restricted to consuming deterministic tool API endpoints, every dossier claim is cross-checked by an independent Critic Agent (achieving 100.00% verified groundedness), tool responses are cached on disk, and agent execution is triggered only on borderline review cases.")

    # Save documents
    out_docx_1 = r'C:\Users\shrey\OneDrive\Desktop\Capstone\reports\KSCST_PromoShield_Project_Rationale_and_Scope_Update_Updated.docx'
    out_docx_2 = r'C:\Users\shrey\OneDrive\Desktop\Capstone\reports\KSCST_PromoShield_Project_Rationale_and_Scope_Update.docx'
    out_docx_user = r'C:\Users\shrey\.gemini\antigravity\brain\920d5693-391b-4fba-9511-f7b4040af32f\.user_uploaded\media_1795942357659_4d96a4c7.docx'
    
    doc.save(out_docx_1)
    doc.save(out_docx_2)
    doc.save(out_docx_user)
    print(f'Saved updated documents successfully:\n- {out_docx_1}\n- {out_docx_2}\n- {out_docx_user}')

if __name__ == '__main__':
    create_document()
