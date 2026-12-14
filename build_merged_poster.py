from pathlib import Path
from pptx import Presentation
from pptx.util import Cm, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE

# Colors matching Inline_Guardrail_A0_Poster.pdf
NAVY_DARK = RGBColor(15, 23, 42)
NAVY_PRIMARY = RGBColor(30, 58, 138)
TEAL_BRIGHT = RGBColor(13, 148, 136)
AMBER = RGBColor(217, 119, 6)
INDIGO = RGBColor(67, 56, 202)
BG_LIGHT = RGBColor(241, 245, 249)
WHITE = RGBColor(255, 255, 255)
ROW_ALT = RGBColor(248, 250, 252)
BORDER_GRAY = RGBColor(203, 213, 225)
TEXT_MAIN = RGBColor(30, 41, 59)
TEXT_MUTED = RGBColor(71, 85, 105)

PASS_BG = RGBColor(220, 252, 231)
PASS_FG = RGBColor(22, 101, 52)
BLOCK_BG = RGBColor(254, 226, 226)
BLOCK_FG = RGBColor(153, 27, 27)
ABSTAIN_BG = RGBColor(254, 243, 199)
ABSTAIN_FG = RGBColor(146, 64, 14)

prs = Presentation()
prs.slide_width = Cm(84.1)   # Exact A0 Portrait width (841 mm)
prs.slide_height = Cm(118.9) # Exact A0 Portrait height (1189 mm)
slide = prs.slides.add_slide(prs.slide_layouts[6])

# Page background
bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Cm(0), Cm(0), Cm(84.1), Cm(118.9))
bg.fill.solid()
bg.fill.fore_color.rgb = BG_LIGHT
bg.line.fill.background()

def add_text(shape, lines, margin_cm=0.4):
    tf = shape.text_frame
    tf.word_wrap = True
    tf.margin_left = Cm(margin_cm)
    tf.margin_right = Cm(margin_cm)
    tf.margin_top = Cm(margin_cm * 0.7)
    tf.margin_bottom = Cm(margin_cm * 0.7)
    for i, (text, size, bold, color, align) in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(size * 0.28)
        run = p.add_run()
        run.text = text
        run.font.name = "Arial"
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = color

def add_card(left, top, width, height, num_str, title_str):
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Cm(left), Cm(top), Cm(width), Cm(height))
    card.adjustments[0] = 0.015
    card.fill.solid()
    card.fill.fore_color.rgb = WHITE
    card.line.color.rgb = BORDER_GRAY
    card.line.width = Pt(1.2)

    badge = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Cm(left + 1.2), Cm(top + 1.1), Cm(1.3), Cm(1.3))
    badge.adjustments[0] = 0.15
    badge.fill.solid()
    badge.fill.fore_color.rgb = NAVY_PRIMARY
    badge.line.fill.background()
    add_text(badge, [(num_str, 18, True, WHITE, PP_ALIGN.CENTER)], margin_cm=0.05)

    hdr = slide.shapes.add_textbox(Cm(left + 2.8), Cm(top + 1.0), Cm(width - 4.0), Cm(1.5))
    add_text(hdr, [(title_str, 22, True, NAVY_DARK, PP_ALIGN.LEFT)], margin_cm=0.05)

    rule = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Cm(left + 1.2), Cm(top + 2.65), Cm(width - 2.4), Cm(0.12))
    rule.fill.solid()
    rule.fill.fore_color.rgb = NAVY_PRIMARY
    rule.line.fill.background()

def style_table(table, rows_data, col_widths):
    for idx, w in enumerate(col_widths):
        table.columns[idx].width = Cm(w)
    for r_idx, row in enumerate(rows_data):
        for c_idx, val in enumerate(row):
            cell = table.cell(r_idx, c_idx)
            cell.fill.solid()
            if r_idx == 0:
                cell.fill.fore_color.rgb = NAVY_PRIMARY
            elif r_idx % 2 == 0:
                cell.fill.fore_color.rgb = ROW_ALT
            else:
                cell.fill.fore_color.rgb = WHITE
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.RIGHT if (c_idx > 0 and any(ch.isdigit() for ch in val) and len(val) < 18) else PP_ALIGN.LEFT
            run = p.add_run()
            run.text = val
            run.font.name = "Arial"
            run.font.size = Pt(13.5)
            run.font.bold = (r_idx == 0)
            run.font.color.rgb = WHITE if r_idx == 0 else TEXT_MAIN

# 1. HEADER BANNER
banner = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Cm(2.0), Cm(1.8), Cm(80.1), Cm(13.2))
banner.adjustments[0] = 0.02
banner.fill.solid()
banner.fill.fore_color.rgb = NAVY_DARK
banner.line.fill.background()
add_text(banner, [
    ("KOREA UNIVERSITY  ·  DEPARTMENT OF DATA SCIENCE  ·  TEAM IPADKIDZ", 15, True, RGBColor(94, 234, 212), PP_ALIGN.LEFT),
    ("Inline Guardrail Microservice: Real-Time NLI Verification for Source-Grounded Lecture RAG", 38, True, WHITE, PP_ALIGN.LEFT),
    ("A containerized DeBERTa-v3-small ONNX verifier for evidence–claim support with PDF page provenance", 20, False, RGBColor(226, 232, 240), PP_ALIGN.LEFT),
    ("Author: Muhammad Aliff Bin Mohd Nawi (Department of Data Science, Korea University)   |   Runtime: FastAPI · Uvicorn · ONNX Runtime (ORT_THREADS=4) · Docker Compose", 15.5, False, RGBColor(203, 213, 225), PP_ALIGN.LEFT),
], margin_cm=1.4)

# 2. TOP KPI STRIP
kpis = [
    ("87.5%", "40-Pair NLI Accuracy", "35/40 both models (89.7% on 39 confirmed; 0 False PASS)", NAVY_PRIMARY),
    ("95.8%", "PDF Workflow BLOCK Recall", "23/24 BLOCK claims caught; overall accuracy 33/36 (91.7%)", TEAL_BRIGHT),
    ("221 ms", "Median E2E Latency (C1)", "208–285 token passages; Server p50 = 212 ms; p99 = 332 ms", AMBER),
    ("240 / 240", "HTTP Load Reliability", "One warm local run across C1/C4/C8; 0 errors (up to 7.10 RPS)", INDIGO),
]
for i, (val, lbl, sub, accent) in enumerate(kpis):
    x = 2.0 + i * 20.3
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Cm(x), Cm(16.2), Cm(19.2), Cm(8.2))
    card.adjustments[0] = 0.04
    card.fill.solid()
    card.fill.fore_color.rgb = WHITE
    card.line.color.rgb = BORDER_GRAY
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Cm(x), Cm(16.2), Cm(19.2), Cm(0.35))
    bar.fill.solid()
    bar.fill.fore_color.rgb = accent
    bar.line.fill.background()
    add_text(card, [
        (val, 32, True, NAVY_DARK, PP_ALIGN.CENTER),
        (lbl, 15, True, TEXT_MAIN, PP_ALIGN.CENTER),
        (sub, 12.5, False, TEXT_MUTED, PP_ALIGN.CENTER),
    ], margin_cm=0.6)

# 3. LEFT COLUMN CARDS (Sections 1-4)
add_card(2.0, 25.6, 38.4, 15.2, "1", "Problem & Research Motivation")
tb1 = slide.shapes.add_textbox(Cm(3.1), Cm(28.7), Cm(36.2), Cm(11.6))
add_text(tb1, [
    ("Lecture RAG assistants can generate plausible answers that reverse relations, omit qualifiers, or introduce unsupported details absent from the source deck.", 15.5, False, TEXT_MAIN, PP_ALIGN.LEFT),
    ("• Why Inline NLI Over Cloud LLM-as-a-Judge: Calling a secondary cloud LLM to audit every draft doubles API cost and adds multi-second tail latency.", 15, False, TEXT_MAIN, PP_ALIGN.LEFT),
    ("• Objective: Verify sentence-level claims against retrieved PDF slide evidence in sub-second time using a local 3-class DeBERTa-v3-small ONNX service.", 15, False, TEXT_MAIN, PP_ALIGN.LEFT),
    ("• Research Question: Where do failures arise—text extraction, retrieval, passage construction, or NLI interpretation?", 15, False, TEXT_MAIN, PP_ALIGN.LEFT),
], margin_cm=0.2)

add_card(2.0, 42.0, 38.4, 23.0, "2", "Methodology: Verification Pipeline & Model Training")
tb2_top = slide.shapes.add_textbox(Cm(3.1), Cm(45.0), Cm(36.2), Cm(2.2))
add_text(tb2_top, [("FastAPI + Uvicorn + ONNX Runtime (ORT_THREADS=4), served via Docker Compose (/v1/demo/pdf and /predict). Generation is optional in local-answer mode.", 15, False, TEXT_MAIN, PP_ALIGN.LEFT)], margin_cm=0.2)

steps = [
    ("1. EXTRACT", "PDF text + pages", NAVY_PRIMARY),
    ("2. GENERATE", "Gemini draft / abstain", NAVY_PRIMARY),
    ("3. RETRIEVE", "Per-claim top-3", NAVY_PRIMARY),
    ("4. VERIFY", "NLI + page evidence", TEAL_BRIGHT),
]
for i, (st_t, st_d, st_c) in enumerate(steps):
    sx = 3.2 + i * 9.2
    sb = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Cm(sx), Cm(47.6), Cm(8.4), Cm(4.2))
    sb.adjustments[0] = 0.08
    sb.fill.solid()
    sb.fill.fore_color.rgb = ROW_ALT
    sb.line.color.rgb = st_c
    sb.line.width = Pt(1.8)
    add_text(sb, [(st_t, 13.5, True, NAVY_DARK, PP_ALIGN.CENTER), (st_d, 12, False, TEXT_MUTED, PP_ALIGN.CENTER)], margin_cm=0.2)

pills = [
    ("PASS: P(entailment) >= 0.50", PASS_BG, PASS_FG),
    ("BLOCK: contra + neutral > 0.50", BLOCK_BG, BLOCK_FG),
    ("ABSTAIN: 0 NLI calls", ABSTAIN_BG, ABSTAIN_FG),
]
for i, (ptxt, pbg, pfg) in enumerate(pills):
    px = 3.2 + i * 12.2
    pl = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Cm(px), Cm(52.4), Cm(11.6), Cm(2.1))
    pl.adjustments[0] = 0.15
    pl.fill.solid()
    pl.fill.fore_color.rgb = pbg
    pl.line.color.rgb = pfg
    add_text(pl, [(ptxt, 12.5, True, pfg, PP_ALIGN.CENTER)], margin_cm=0.1)

tb2_bot = slide.shapes.add_textbox(Cm(3.1), Cm(55.0), Cm(36.2), Cm(9.5))
add_text(tb2_bot, [
    ("• Task. DeBERTa jointly encodes evidence and a claim (up to 512 tokens) and predicts entailment, contradiction, or neutral.", 14.5, False, TEXT_MAIN, PP_ALIGN.LEFT),
    ("• Training data. We used 1,883 labeled pairs from WANLI, reviewed PAWS paraphrases, synthetic role and voice examples, and lecture material.", 14.5, False, TEXT_MAIN, PP_ALIGN.LEFT),
    ("• Fine-tuning. We fine-tuned NLI DeBERTa-v3-small for one epoch with AdamW (learning rate 10⁻⁶, batch size 4).", 14.5, False, TEXT_MAIN, PP_ALIGN.LEFT),
    ("• Objective. Cross-entropy rewarded correct labels. A distillation loss encouraged the model to retain the pretrained model’s predictions.", 14.5, False, TEXT_MAIN, PP_ALIGN.LEFT),
    ("• Selection. We evaluated every 75 steps and selected step 75 for the lecture-domain comparison (validation macro-F1 of 0.7935).", 14.5, False, TEXT_MAIN, PP_ALIGN.LEFT),
    ("• Deployment. The Docker benchmark used a separate checkpoint, deberta_voice_run1, exported to FP32 ONNX.", 14.5, False, TEXT_MAIN, PP_ALIGN.LEFT),
], margin_cm=0.2)

add_card(2.0, 66.2, 38.4, 21.6, "3", "Evaluation Corpora & Multi-Layer Protocol")
t3_shape = slide.shapes.add_table(4, 3, Cm(3.2), Cm(69.5), Cm(36.0), Cm(6.4))
style_table(t3_shape.table, [
    ["Lecture PDF Deck", "Pages", "Domain & Structural Characteristics"],
    ["06_Japanese Colonization.pdf", "32", "Korean history; dense bullets & telegraphic fragments"],
    ["[COM] Week 4 Mozart 1.pdf", "3", "Music history; narrative prose & cross-sentence pronouns"],
    ["13. Heuristic Evaluation.pdf", "24", "HCI principles; numbered rules & nested sub-bullets"],
], [13.5, 3.5, 19.0])
tb3 = slide.shapes.add_textbox(Cm(3.1), Cm(76.4), Cm(36.2), Cm(10.8))
add_text(tb3, [
    ("• Layer A (40-Pair PyTorch Comparison): FP32 benchmark between pretrained nli-deberta-v3-small and deberta_lecture_domain_run1 across 5 slices, plus post-hoc evidence review (39 confirmed).", 14.5, False, TEXT_MAIN, PP_ALIGN.LEFT),
    ("• Layer B (36-Case PDF Workflow + 10-Scenario Web Audit): Separate non-pooled evaluations of retrieval, citation page agreement, and verifier accuracy.", 14.5, False, TEXT_MAIN, PP_ALIGN.LEFT),
    ("• Layer C (240-Request Docker HTTP Benchmark): Measured lengths (208–285 tokens) at concurrency 1, 4, and 8.", 14.5, False, TEXT_MAIN, PP_ALIGN.LEFT),
], margin_cm=0.2)

add_card(2.0, 89.0, 38.4, 24.4, "4", "Error Analysis & Evidence Review")
tb4_top = slide.shapes.add_textbox(Cm(3.1), Cm(92.0), Cm(36.2), Cm(3.4))
add_text(tb4_top, [("Bimodal separation on 40 pairs: true BLOCK scored 0.0000–0.0011 (median 0.0001) vs. detected PASS 0.6373–0.9989 (median 0.9983). Shared misses (<0.10):", 14.5, False, TEXT_MAIN, PP_ALIGN.LEFT)], margin_cm=0.2)
t4_shape = slide.shapes.add_table(6, 4, Cm(3.2), Cm(95.6), Cm(36.0), Cm(11.2))
style_table(t4_shape.table, [
    ["Case ID", "Slice", "FT Prob", "Possible Contributor (Requires Testing)"],
    ["moz_para_01", "Paraphrase", "0.0972", "Pronoun coreference ('he' -> 'Mozart') + paraphrase"],
    ["moz_para_04*", "Paraphrase*", "0.0043", "Pronoun + added specificity ('quartets' vs. 'string quartets')"],
    ["hci_para_03", "Paraphrase", "0.0097", "High-abstraction paraphrase with low lexical overlap"],
    ["col_neg_pass_03", "Negation", "0.0015", "Telegraphic slide fragment omitting subject ('Koreans')"],
    ["hci_neg_pass_01", "Negation", "0.0006", "Multi-line header/list dependency ('Without Users:')"],
], [7.8, 6.2, 4.2, 17.8])
tb4_bot = slide.shapes.add_textbox(Cm(3.1), Cm(107.4), Cm(36.2), Cm(5.4))
add_text(tb4_bot, [("*Post-Hoc Evidence Review: 39/40 excerpts explicitly support their labels; excluding under-specified moz_para_04 yields 35/39 (89.7% accuracy, 0.8957 Macro-F1) with 0 False PASS. Post-hoc sensitivity analysis, not a new independent test.", 14, True, NAVY_PRIMARY, PP_ALIGN.LEFT)], margin_cm=0.2)

# 4. RIGHT COLUMN CARDS (Sections 5-7)
add_card(41.8, 25.6, 40.3, 35.8, "5", "Model & End-to-End PDF Workflow Results")
if Path("fig1_eval_accuracy.png").exists():
    slide.shapes.add_picture("fig1_eval_accuracy.png", Cm(43.2), Cm(28.8), width=Cm(37.5))
t5_shape = slide.shapes.add_table(6, 6, Cm(43.0), Cm(44.2), Cm(37.9), Cm(9.2))
style_table(t5_shape.table, [
    ["Evaluation Suite", "Correct", "Acc.", "F1", "BLOCK Rec.", "False PASS"],
    ["Pretrained DeBERTa (40-pair)", "35/40", "87.5%", "0.8730", "100.0% (20/20)", "0"],
    ["Fine-tuned lecture_domain (40)", "35/40", "87.5%", "0.8730", "100.0% (20/20)", "0"],
    ["Confirmed Subset (post-hoc 39)", "35/39", "89.7%", "0.8957", "100.0% (20/20)", "0"],
    ["Local PDF Workflow (Docker)", "33/36", "91.7%", "0.9042", "95.8% (23/24)", "1"],
    ["Web-Demo E2E Audit†", "9/10", "90.0%", "—", "100.0% (3/3)", "0 of 3"],
], [14.2, 4.3, 4.2, 4.2, 6.8, 4.2])
tb5 = slide.shapes.add_textbox(Cm(43.0), Cm(53.8), Cm(37.9), Cm(7.2))
add_text(tb5, [
    ("• Zero Out-of-Domain Regression: 100% on Reversed Roles (6/6), Unsupported Detail (5/5), and Ambiguous Claims (5/5); exact McNemar p = 1.0000.", 14, False, TEXT_MAIN, PP_ALIGN.LEFT),
    ("• 36-Case PDF Workflow: Annotated pages retrieved for 12/12 supported claims; 86/86 excerpts matched cited pages (34/36 on reviewed passages).", 14, False, TEXT_MAIN, PP_ALIGN.LEFT),
    ("• 10-Scenario Web Audit (†): User-reported 10 scenarios (9/9 extractions, 8/8 citations, 1/1 abstention, 5/5 400/422 checks); not pooled with 36-case test.", 14, False, TEXT_MAIN, PP_ALIGN.LEFT),
], margin_cm=0.1)

add_card(41.8, 62.6, 40.3, 29.8, "6", "Docker Concurrent Load & Latency Benchmarks")
if Path("fig2_docker_latency_2.png").exists():
    slide.shapes.add_picture("fig2_docker_latency_2.png", Cm(43.2), Cm(65.8), width=Cm(37.5))
t6_shape = slide.shapes.add_table(4, 8, Cm(43.0), Cm(81.5), Cm(37.9), Cm(7.2))
style_table(t6_shape.table, [
    ["Conc.", "Success", "Err.", "Throughput", "Srv p50", "E2E p50", "E2E p95", "E2E p99"],
    ["1", "80 / 80", "0", "4.49 RPS", "212.25 ms", "220.97 ms", "272.90 ms", "332.38 ms"],
    ["4", "80 / 80", "0", "5.76 RPS", "659.88 ms", "669.75 ms", "930.31 ms", "1083.49 ms"],
    ["8", "80 / 80", "0", "7.10 RPS", "1104.33 ms", "1128.67 ms", "1424.77 ms", "1524.28 ms"],
], [3.2, 4.6, 2.8, 5.5, 5.4, 5.4, 5.5, 5.5])
tb6 = slide.shapes.add_textbox(Cm(43.0), Cm(89.1), Cm(37.9), Cm(2.8))
add_text(tb6, [("One warm benchmark run (208–285 tokens, ORT_THREADS=4, 80 reqs/level); p99 estimates from 80 requests are noisy.", 13.5, False, TEXT_MUTED, PP_ALIGN.LEFT)], margin_cm=0.1)

add_card(41.8, 93.6, 40.3, 19.8, "7", "Conclusions & Future Engineering Roadmap")
tb7 = slide.shapes.add_textbox(Cm(43.0), Cm(96.6), Cm(37.9), Cm(16.2))
add_text(tb7, [
    ("• Summary & Scope: Working source-grounded NLI verifier with PDF page evidence (91.7% PDF workflow accuracy, 220.97 ms median E2E latency at C1, 0 HTTP errors in 240 load requests). Finite samples and text-only extraction do not establish zero leakage (1 False PASS in the 36-case run), fine-tuning superiority, or production readiness.", 14, False, TEXT_MAIN, PP_ALIGN.LEFT),
    ("• Next Step 1 — Literal Slide-Header Context Injection: Prepend literal slide titles and section headers during chunk construction to resolve omitted subjects without fabricating entities.", 14, False, TEXT_MAIN, PP_ALIGN.LEFT),
    ("• Next Step 2 — Sentence/Bullet-Aware Passage Boundaries: Test sentence- and bullet-boundary splitting against the baseline to prevent mid-clause truncation (e.g., case P4).", 14, False, TEXT_MAIN, PP_ALIGN.LEFT),
    ("• Next Step 3 — Controlled Capacity & Replica Testing: Benchmark CPU/memory footprints, repeated tail latencies, and multi-replica scaling under sustained classroom demo traffic.", 14, False, TEXT_MAIN, PP_ALIGN.LEFT),
], margin_cm=0.1)

# 5. FOOTER
footer = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Cm(2.0), Cm(114.6), Cm(80.1), Cm(2.7))
footer.adjustments[0] = 0.08
footer.fill.solid()
footer.fill.fore_color.rgb = NAVY_DARK
footer.line.fill.background()
add_text(footer, [
    ("Inline Guardrail Microservice  ·  Team ipadkidz  ·  Korea University (Fall 2026)     |     Checkpoint Scope: PyTorch = deberta_lecture_domain_run1; Docker/PDF = deberta_voice_run1/optimized/deberta_fp32.onnx", 14.5, False, WHITE, PP_ALIGN.CENTER)
], margin_cm=0.3)

prs.save("Inline_Guardrail_A0_Merged.pptx")
print("Saved Inline_Guardrail_A0_Merged.pptx (84.1 cm x 118.9 cm A0 Portrait)")
