"""Phase 18: Generate 12-Slide PromoShield Capstone-II & KSCST Defense Deck (.pptx)."""

from pathlib import Path
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

OUT_PATH = Path("reports/PromoShield_Capstone_Defense_Deck.pptx")

BG_DARK = RGBColor(15, 23, 42)       # Slate 900
CARD_BG = RGBColor(30, 41, 59)       # Slate 800
ACCENT_EMERALD = RGBColor(16, 185, 129)
ACCENT_CYAN = RGBColor(34, 211, 238)
ACCENT_ROSE = RGBColor(244, 63, 94)
TEXT_LIGHT = RGBColor(241, 245, 249)
TEXT_MUTED = RGBColor(148, 163, 184)
BORDER_SLATE = RGBColor(51, 65, 85)


def _style_bg(slide):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = BG_DARK


def _add_header(slide, title: str, subtitle: str, slide_num: int):
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.08))
    bar.fill.solid()
    bar.fill.fore_color.rgb = ACCENT_EMERALD
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.6), Inches(0.28), Inches(11.4), Inches(0.9))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(26)
    p.font.bold = True
    p.font.color.rgb = TEXT_LIGHT

    p2 = tf.add_paragraph()
    p2.text = subtitle
    p2.font.size = Pt(13)
    p2.font.color.rgb = ACCENT_EMERALD

    num_tb = slide.shapes.add_textbox(Inches(12.2), Inches(0.32), Inches(0.7), Inches(0.4))
    np_p = num_tb.text_frame.paragraphs[0]
    np_p.text = f"{slide_num}/12"
    np_p.alignment = PP_ALIGN.RIGHT
    np_p.font.size = Pt(11)
    np_p.font.color.rgb = TEXT_MUTED


def _add_bullets_card(slide, left, top, width, height, heading: str, bullets: list[str], accent=ACCENT_EMERALD):
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    card.fill.solid()
    card.fill.fore_color.rgb = CARD_BG
    card.line.color.rgb = BORDER_SLATE
    card.line.width = Pt(1)

    tb = slide.shapes.add_textbox(Inches(left + 0.22), Inches(top + 0.16), Inches(width - 0.44), Inches(height - 0.3))
    tf = tb.text_frame
    tf.word_wrap = True

    h = tf.paragraphs[0]
    h.text = heading
    h.font.size = Pt(15)
    h.font.bold = True
    h.font.color.rgb = accent
    h.space_after = Pt(8)

    for b in bullets:
        p = tf.add_paragraph()
        p.text = f"•  {b}"
        p.font.size = Pt(12.5)
        p.font.color.rgb = TEXT_LIGHT
        p.space_after = Pt(6)


def _add_image_safe(slide, path: str, left, top, max_w, max_h):
    p = Path(path)
    if not p.exists():
        return
    from PIL import Image
    with Image.open(p) as im:
        w_px, h_px = im.size
    aspect = w_px / max(1, h_px)
    box_aspect = max_w / max(0.1, max_h)
    if aspect >= box_aspect:
        w = max_w
        h = max_w / aspect
    else:
        h = max_h
        w = max_h * aspect
    x = left + (max_w - w) / 2.0
    y = top + (max_h - h) / 2.0
    slide.shapes.add_picture(str(p), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def _set_notes(slide, text: str):
    slide.notes_slide.notes_text_frame.text = text


def build_deck():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # Slide 1: Title
    s1 = prs.slides.add_slide(blank)
    _style_bg(s1)
    accent_bar = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(1.4), Inches(0.12), Inches(4.5))
    accent_bar.fill.solid()
    accent_bar.fill.fore_color.rgb = ACCENT_EMERALD
    accent_bar.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(1.2), Inches(1.45), Inches(11.2), Inches(4.6))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = "ALLIANCE UNIVERSITY  |  KSCST 50TH SERIES  |  CAPSTONE PROJECT II"
    p0.font.size = Pt(13)
    p0.font.bold = True
    p0.font.color.rgb = ACCENT_EMERALD
    p0.space_after = Pt(14)

    p1 = tf.add_paragraph()
    p1.text = "PromoShield: Explainable Multi-Relational Graph Analytics & Critic-Verified Agentic AI for Promotion Abuse Detection"
    p1.font.size = Pt(31)
    p1.font.bold = True
    p1.font.color.rgb = TEXT_LIGHT
    p1.space_after = Pt(20)

    p2 = tf.add_paragraph()
    p2.text = "Team: Shreya Reddy A (Leader) • Kollareddy Lalith S. Reddy • Darshan E.S • Harish S.P"
    p2.font.size = Pt(15)
    p2.font.color.rgb = ACCENT_CYAN
    p2.space_after = Pt(8)

    p3 = tf.add_paragraph()
    p3.text = "Guides: Dr. Sridhar D & Dr. Oswalt Manoj S  |  Department of CSE, Bengaluru"
    p3.font.size = Pt(14)
    p3.font.color.rgb = TEXT_MUTED
    p3.space_after = Pt(20)

    p4 = tf.add_paragraph()
    p4.text = "22.45M Transactions  •  3.27M Users  •  0.7266 Test PR-AUC (+244% Lift)  •  100.00% Precision@100  •  Live LangGraph + React UI"
    p4.font.size = Pt(13)
    p4.font.bold = True
    p4.font.color.rgb = TEXT_LIGHT
    _set_notes(s1, "Introduce PromoShield as a full-stack anti-abuse platform transforming 22.45M raw orders into calibrated risk scores, graph forensics, and critic-verified human review dossiers.")

    # Slide 2: Problem Statement
    s2 = prs.slides.add_slide(blank)
    _style_bg(s2)
    _add_header(s2, "Problem Statement: Why Single-Account Detection Fails",
                "Coordinated puppet syndicates camouflage per-account velocity", 2)
    _add_bullets_card(s2, 0.6, 1.45, 5.9, 5.4, "The Camouflage Challenge", [
        "Syndicates operate farms of low-velocity 'puppet' accounts to farm welcome vouchers, referral bounties, and flash-sale subsidies.",
        "Industry context (Bureau 2026): 256 coordinated clusters uncovered (~45,000 accounts across 9,000 devices).",
        "Empirical proof on PPA: fraud rate stays flat (21.05%–21.14%) across all order-volume deciles.",
        "Behavioral-only XGBoost achieves 0.2124 Test PR-AUC vs. 0.2111 random chance (0.5056 ROC-AUC)."
    ], ACCENT_ROSE)
    _add_bullets_card(s2, 6.8, 1.45, 5.9, 5.4, "PromoShield Operational Requirements", [
        "Collective Graph Modeling: Expose coordination across shared stores, share links, coupons, and pickup hubs.",
        "Zero Target Leakage: Strict temporal & out-of-fold hygiene so offline accuracy reflects production generalization.",
        "Probability Calibration: Convert uncalibrated margins into Bayes-optimal triage thresholds (p* = 0.0909).",
        "Human-in-the-Loop Governance: No autonomous bans; provide TreeSHAP + Critic-verified agent dossiers."
    ], ACCENT_EMERALD)
    _set_notes(s2, "Emphasize that individual behavioral features carry zero signal on the PPA dataset—only relational structure exposes organized syndicates.")

    # Slide 3: Dataset & Multi-Relational Schema
    s3 = prs.slides.add_slide(blank)
    _style_bg(s3)
    _add_header(s3, "Dataset & Multi-Relational Graph Schema",
                "Public Promotion Abuse (PPA) Benchmark — 22.45M Orders, 3.27M Users, 8 Modalities", 3)
    _add_bullets_card(s3, 0.6, 1.45, 5.8, 5.4, "Scale & Partitioning", [
        "22,456,547 transactions (May 13–28) ingested via DuckDB (<4 GB RAM).",
        "3,267,961 accounts; ~10.01M multi-relational edges across r1–r8.",
        "305,617 labeled (22.42% fraud) + 2,962,344 unlabeled accounts (90.65%).",
        "Frozen benchmark: 63,179 users (21.11% fraud), 70/15/15 split (seed=42).",
        "Chronological split: May 13–20 Train -> May 20–28 Held-Out Test."
    ], ACCENT_CYAN)
    _add_bullets_card(s3, 6.7, 1.45, 6.0, 5.4, "8 Relation Modalities & Fraud Homophily", [
        "r4 (Retail Store / Pickup Hub): 84.00% fraud homophily (Peak anchor).",
        "r2 (Invitation Share Link): 81.05% fraud homophily.",
        "r7 (Coupon Code): 80.06% homophily (when context-scoped).",
        "r1 (Delivery Location), r3 (Delivery Identity), r5 (Group Team), r6 (Promo), r8 (Stimulation).",
        "Louvain clustering yields 199,500 communities across 3.27M users."
    ], ACCENT_EMERALD)
    _set_notes(s3, "Highlight that private platform linkages r2 and r4 in edge.csv carry >80% fraud homophily.")

    # Slide 4: Resolving Bipartite Explosion
    s4 = prs.slides.add_slide(blank)
    _style_bg(s4)
    _add_header(s4, "Engineering Breakthrough: Resolving Bipartite Explosion",
                "Diagnosing and fixing the 0.2282 random-chance Colab graph join bug", 4)
    _add_bullets_card(s4, 0.6, 1.45, 5.7, 5.4, "Root-Cause Audit & Fix", [
        "Early prototype joined users solely on relation_value across 8 days -> giant spurious cliques (0.2282 Val PR-AUC).",
        "Audit proof: 90.56% of r7 coupon pairs bought different SKUs; 88.34% bought on different days.",
        "Fix: Spatial-temporal context scoping (same order_time + sku_id + group <= 10 + IDF weighting).",
        "Pruned 11.61M raw context edges to 695,040 high-precision edges (96.87% Louvain purity).",
        "Integrated full 8-modality edge.csv topology for complete syndicate coverage."
    ], ACCENT_EMERALD)
    _add_image_safe(s4, "reports/figures/promoshield_collusion_ring.png", 6.5, 1.4, 6.25, 5.5)
    _set_notes(s4, "Show the real Louvain Community #3043890 (26 nodes, 325 private anchor edges, 100% fraud ratio) exposed after resolving bipartite explosion.")

    # Slide 5: Zero-Leakage OOF Encoding
    s5 = prs.slides.add_slide(blank)
    _style_bg(s5)
    _add_header(s5, "Mathematical Rigor: Zero-Leakage OOF Target Encoding",
                "Eliminating community prior leakage with K-Fold Bayesian smoothing & negative controls", 5)
    _add_bullets_card(s5, 0.6, 1.45, 5.9, 5.4, "Leakage Safeguards", [
        "Louvain community detection runs purely on structural edges (zero label access).",
        "5-Fold Out-of-Fold (OOF) Bayesian smoothing (alpha = 10.0) isolates each training fold.",
        "Validation, test, and unlabeled inference read strictly train-only aggregates (prior = 0.2111).",
        "4/4 automated pytest safeguards (tests/test_leakage_safeguards.py) verify zero self-label contribution."
    ], ACCENT_CYAN)
    _add_bullets_card(s5, 6.8, 1.45, 5.9, 5.4, "Quantified Leakage Audit", [
        "Naive leaked global encoding artificially inflates XGBoost Test PR-AUC by +0.0225 (0.7442 vs 0.7217).",
        "Naive leaked encoding inflates Logistic Regression Test PR-AUC by +0.0683.",
        "Shuffled-Label Negative Control collapses XGBoost Val PR-AUC to 0.2279 (chance).",
        "Live tool layer (feature_tools.py) uses cached train-only OOF map for unbiased serving."
    ], ACCENT_ROSE)
    _set_notes(s5, "Explain why naive community target encoding inflates metrics and how PromoShield mathematically proves zero leakage.")

    # Slide 6: System Architecture
    s6 = prs.slides.add_slide(blank)
    _style_bg(s6)
    _add_header(s6, "End-to-End 5-Stage System Architecture",
                "From 22.45M DuckDB logs to GraphSAGE + Stacking ML + LangGraph + React UI", 6)
    _add_image_safe(s6, "reports/figures/promoshield_system_architecture.png", 0.6, 1.35, 12.1, 4.35)
    _add_bullets_card(s6, 0.6, 5.82, 12.1, 1.3, "Production Feature Vector (55 Dimensions)", [
        "14 Behavioral Features (DuckDB)  +  7 Graph Degree Features  +  Louvain Community Size  +  OOF Community Prior  +  32 PyG GraphSAGE Embeddings"
    ], ACCENT_EMERALD)
    _set_notes(s6, "Walk through the 5 stages: DuckDB/Parquet, Louvain+GraphSAGE, 55-feature store, Stacking+Calibration+TreeSHAP, FastAPI+React+River ADWIN.")

    # Slide 7: Empirical Results & Chronological Stability
    s7 = prs.slides.add_slide(blank)
    _style_bg(s7)
    _add_header(s7, "Empirical Results: Ablation & Chronological Generalization",
                "Stacking Ensemble + GraphSAGE achieves 0.7266 Test PR-AUC & 100.00% Precision@100", 7)
    _add_image_safe(s7, "reports/figures/promoshield_ablation_performance.png", 0.55, 1.4, 6.2, 5.4)
    _add_bullets_card(s7, 6.95, 1.45, 5.8, 5.4, "Frozen & Chronological Benchmarks", [
        "Behavioral Only (XGB): 0.2124 Test PR-AUC | 0.5056 ROC-AUC | 20.00% P@100.",
        "GraphSAGE Standalone (PyG): 0.4702 Test PR-AUC | 0.7484 ROC-AUC | 88.00% P@100.",
        "Combined PromoShield (XGB OOF): 0.7217 Test PR-AUC | 0.8709 ROC-AUC.",
        "Stacking + GNN (XGB+LGBM+Cat): 0.7266 Test PR-AUC (+244% lift) | 0.8734 ROC-AUC | 100.00% P@100 | 93.80% P@500.",
        "Chronological Split (May 13-20 -> May 20-28): 0.7192 Test PR-AUC (Delta = -0.0025)."
    ], ACCENT_EMERALD)
    _set_notes(s7, "Point out that top-100 precision is 100% and chronological decay is only -0.0025 PR-AUC.")

    # Slide 8: Calibration & TreeSHAP
    s8 = prs.slides.add_slide(blank)
    _style_bg(s8)
    _add_header(s8, "Probability Calibration, Cost Threshold & TreeSHAP",
                "Isotonic calibration (-22.3% Brier error) + exact local Shapley attributions", 8)
    _add_image_safe(s8, "reports/figures/promoshield_pr_roc_calibration.png", 0.55, 1.35, 12.2, 2.75)
    _add_image_safe(s8, "reports/figures/promoshield_treeshap_waterfall.png", 0.55, 4.2, 12.2, 2.95)
    _set_notes(s8, "Explain Isotonic calibration (Brier 0.1307 -> 0.1016), Bayes threshold p* = 0.0909 (C_FP=$10, C_FN=$100), and TreeSHAP drivers (OOF rate, gnn_emb_28, degree, community_size).")

    # Slide 9: Critic-Verified Multi-Agent Workflow
    s9 = prs.slides.add_slide(blank)
    _style_bg(s9)
    _add_header(s9, "Critic-Verified Multi-Agent Investigation (LangGraph)",
                "Deterministic FastAPI/DuckDB tools + Gemini 2.5 Flash + 5-check Critic auditing", 9)
    _add_image_safe(s9, "reports/figures/promoshield_multiagent_workflow.png", 0.55, 1.4, 6.2, 5.4)
    _add_bullets_card(s9, 6.95, 1.45, 5.8, 5.4, "Live Blinded Benchmark (N=100, Gemini 2.5 Flash)", [
        "Test labels strictly quarantined from all agent tools during evaluation.",
        "100.00% Factual Groundedness across all 100 cases (5 numeric & policy assertions).",
        "86.00% Fraud Recall (43/50 caught) | 66.15% Precision | 74.78% F1 | 71.00% Accuracy at p* = 0.0909.",
        "Strict HITL Governance: Agents never alter ML scores or execute auto-bans.",
        "Real-time SSE thought-process streaming to React dashboard."
    ], ACCENT_CYAN)
    _set_notes(s9, "Highlight the jump from 6% recall (pre-fix offline) to 86% recall + 100% live Gemini 2.5 Flash groundedness.")

    # Slide 10: Phase 16 Batch Inference & Drift
    s10 = prs.slides.add_slide(blank)
    _style_bg(s10)
    _add_header(s10, "Phase 16: 2.96M Batch Scoring & River ADWIN Drift Monitor",
                "Chunked DuckDB inference in 37.86s + PSI / KS / ADWIN streaming observability", 10)
    _add_bullets_card(s10, 0.6, 1.45, 5.8, 5.4, "Production Batch Inference & Monitoring", [
        "Scored all 2,962,344 unlabeled accounts in 37.86 seconds (39.79 MB Parquet).",
        "Action routing: 85,281 RECOMMEND_RESTRICTION (202 CRITICAL, 85,079 HIGH), 2,786,924 MANUAL_REVIEW, 90,139 AUTO_PASS.",
        "18/22 features stable (transaction_count PSI = 0.0085, unique_skus PSI = 0.0062).",
        "River ADWIN (delta=0.002, 5 alerts) flagged labeled-vs-unlabeled degree shift (10.48 vs 5.58) & zero-padded GNN score shift (PSI = 3.2119)."
    ], ACCENT_EMERALD)
    _add_image_safe(s10, "reports/screenshots/08_drift_monitoring_adwin.png", 6.6, 1.4, 6.15, 5.5)
    _set_notes(s10, "Show how River ADWIN immediately caught both real population topology shift and the zero-padded GNN embedding shift.")

    # Slide 11: Phase 17 Full-Stack Live UI & Verification
    s11 = prs.slides.add_slide(blank)
    _style_bg(s11)
    _add_header(s11, "Phase 17: Live React + FastAPI Integration & E2E Testing",
                "VITE_USE_MOCKS=false • Cytoscape.js • SSE Streaming • Docker Compose • 16/16 Pytest", 11)
    _add_image_safe(s11, "reports/screenshots/04_community_graph_cytoscape.png", 0.55, 1.4, 6.0, 2.75)
    _add_image_safe(s11, "reports/screenshots/06_agent_investigation_sse.png", 0.55, 4.25, 6.0, 2.75)
    _add_bullets_card(s11, 6.75, 1.45, 6.0, 5.5, "Verified Production Stack", [
        "8 live UI routes wired to FastAPI + DuckDB: Overview, Model Eval, TreeSHAP Lookup, Cytoscape Explorer, Triage, SSE Investigation, Review Queue, Drift & Audit Log.",
        "Containerized via Dockerfile, frontend/Dockerfile (Nginx SSE proxy), and docker-compose.yml.",
        "16/16 Pytest checks passing: leakage safeguards, graph scoping, live FastAPI endpoints, SSE streaming, and Playwright E2E browser workflow.",
        "Zero uncaught frontend page errors during live Playwright E2E verification."
    ], ACCENT_EMERALD)
    _set_notes(s11, "Highlight the live Playwright E2E test proving the full Triage -> SSE Investigation -> Cytoscape -> Human Review -> Audit Log loop.")

    # Slide 12: Limitations, Future Work & Conclusion
    s12 = prs.slides.add_slide(blank)
    _style_bg(s12)
    _add_header(s12, "Limitations, Future Roadmap & Conclusion",
                "From 22.45M raw transactions to IEEE manuscript & production-ready platform", 12)
    _add_bullets_card(s12, 0.6, 1.45, 5.9, 5.4, "Known Limitations & Roadmap", [
        "Zero-Padded Unlabeled GNN Embeddings: Motivates full-graph mini-batch GraphSAGE NeighborLoader inference across all 3.27M nodes.",
        "Shared Physical Pickup Hubs (r4): Co-located legitimate shoppers require strict HITL analyst adjudication.",
        "Roadmap: Temporal Graph Networks (TGN) for streaming edge dynamics & automated ADWIN-triggered calibration refresh."
    ], ACCENT_CYAN)
    _add_bullets_card(s12, 6.8, 1.45, 5.9, 5.4, "Key Capstone Takeaways", [
        "Resolved bipartite explosion -> 96.87% community purity & 0.7266 Test PR-AUC (+244% lift, 100% P@100).",
        "Mathematically verified zero-leakage OOF pipeline + 0.7192 chronological PR-AUC.",
        "Calibrated TreeSHAP + live Gemini 2.5 Flash LangGraph Critic (100% groundedness, 86% recall).",
        "2.96M batch scoring in 37.86s + River ADWIN drift monitor + containerized React/FastAPI UI."
    ], ACCENT_EMERALD)
    _set_notes(s12, "Summarize the complete scientific and engineering arc of PromoShield and invite panel questions.")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PATH))
    print(f"Saved 12-slide defense deck to {OUT_PATH}")


if __name__ == "__main__":
    build_deck()
