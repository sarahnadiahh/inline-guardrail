# Poster update: latest frozen lecture-transfer candidate

Applies to Inline_Guardrail_A0_Merged.pptx.pdf. Replace the old training description
and primary 40-pair table together; do not attach the new results to the old model.

## Methodology — copy-ready replacement bullets

- **Task:** DeBERTa-v3-small jointly encodes an evidence passage and claim (maximum 512 tokens) and predicts entailment, contradiction or neutral.
- **Training data:** 3,743 pairs: 3,000 ANLI training examples, 600 WANLI replay examples and 143 locally reviewed lecture pairs. A stratified sample of 60 ANLI train/development pairs was locally reviewed; the remaining ANLI examples retained their public labels.
- **Fine-tuning:** Starting from pretrained NLI DeBERTa-v3-small, we trained the six encoder layers and classification head for 240 optimization steps using AdamW, learning rate 1e-6, batch size 4 and seed 42. Embeddings remained frozen.
- **Objective:** Three-class cross-entropy. This candidate used no distillation or auxiliary loss.
- **Validation:** Evaluated every 80 steps on 600 ANLI development pairs, with 36 previous regression cases and 30 lecture-development cases checked separately through a combined guard. The final-step candidate was retained for a frozen lecture-transfer evaluation despite failing the primary ANLI BLOCK-recall requirement.
- **Deployment scope:** This candidate was evaluated in PyTorch FP32, then exported to verified FP32 ONNX and activated in the local experimental demo. The earlier Docker benchmark and PDF workflow used a separate ONNX FP32 checkpoint; their speed and accuracy results do not measure this new candidate.

Keep the extract → generate → retrieve → verify diagram as the application
workflow. The 48-pair comparison supplies evidence directly and therefore does
not measure that entire workflow. Keep the 0.50 entailment threshold. A claim
passes if any checked passage passes; an answer passes only if all checked
claims pass. Abstention is a generation/application state, not a fourth NLI class.

## Experimental setup — copy-ready replacement

**Dataset:** We evaluated pretrained DeBERTa-v3-small and the frozen fine-tuned
candidate on 48 locally reviewed evidence–claim pairs from two reserved lecture
PDFs (Bach and Week 14). The set contains 16 supported and 32 contradicted or
unsupported claims across 16 passage families. Both documents come from the same
music course; recurring composers limit topic independence.

**Configuration:** Both models used the same literal evidence passages, claims,
tokenization, PyTorch FP32 backend and fixed entailment threshold of 0.50.
Candidate weights and evaluation rules were frozen before test drafting; labels
were locally confirmed before scoring. No input required truncation.

**Metrics:** Accuracy, macro-F1, BLOCK recall, false PASS and false BLOCK, plus
paired gains/regressions and per-document results. This is a supplied-evidence
classifier evaluation, not a PDF retrieval or Gemini-generation evaluation.

## Primary results table

| Model | Accuracy | Macro-F1 | BLOCK recall | False PASS | False BLOCK |
|---|---:|---:|---:|---:|---:|
| Pretrained DeBERTa | 75.0% (36/48) | 0.6211 | 100.0% | 0 | 12 |
| Fine-tuned candidate | 85.4% (41/48) | 0.8333 | 90.6% | 3 | 4 |

**Interpretation:** Fine-tuning increased accuracy by 10.4 percentage points on
this two-document test, correcting eight previously wrong decisions while
introducing three regressions. It reduced false BLOCKs but introduced three
false PASSs; higher accuracy did not mean uniformly safer verification.

**Broader development trade-off:** ANLI accuracy decreased from 58.5% to 55.7%,
and BLOCK recall decreased from 80.0% to 68.3%. The candidate therefore did not
meet the original primary selection requirement. It was later activated only
in the local experimental demo after ONNX parity verification.

## Replacement confusion matrices

Rows = actual PASS, BLOCK. Columns = predicted PASS, BLOCK.

Pretrained:

| | Predicted PASS | Predicted BLOCK |
|---|---:|---:|
| Actual PASS | 4 | 12 |
| Actual BLOCK | 0 | 32 |

Fine-tuned candidate:

| | Predicted PASS | Predicted BLOCK |
|---|---:|---:|
| Actual PASS | 12 | 4 |
| Actual BLOCK | 3 | 29 |

Color correct diagonal cells green and errors orange/red. Use the same ordering
and color scale for both. Do not reuse the old 15/5/0/20 matrices.

## Optional compact per-document table

| Document | Pretrained | Fine-tuned candidate |
|---|---:|---:|
| Bach | 19/24 | 22/24 |
| Week 14 | 17/24 | 19/24 |

## Related poster corrections

- Keep the earlier 33/36 PDF workflow and 240-request benchmark separately labeled
  as results of the earlier deployed ONNX model. Do not imply 220.97 ms is the
  new candidate's latency or end-to-end Gemini/PDF latency.
- Replace the conclusion's blanket “fine-tuning superiority remains unestablished”
  with: “Fine-tuning improved accuracy on the two-document lecture test, but
  introduced false PASSs and reduced ANLI BLOCK recall; broad superiority and
  production readiness remain unestablished.”
- Replace “one false PASS” with dataset-specific counts: one in the earlier
  36-case PDF workflow; three in the new 48-pair candidate comparison.
- Preserve the earlier 40-pair comparison in the report or mention it as an
  earlier checkpoint pilot with identical decisions. It is a different checkpoint
  and label scope, not a competing version of the new 48-case result. One original
  label was subsequently flagged insufficient evidence.
- The local Docker demo now supports the experimental candidate through a
  reversible compose override. Label it experimental; its earlier 240-request
  benchmark has not been repeated. The native launcher still uses the old model.

## Provenance

- Training: training_data/anli_replay_pilot_20261216/manifest.json
- Candidate: training_runs/deberta_anli_replay_retained_run1/candidate_epoch_1
- Frozen protocol: training_data/reserved_lecture_test_20261216/protocol.json
- Test report: training_runs/reserved_lecture_transfer_20261216/report.json
- Test decisions: training_runs/reserved_lecture_transfer_20261216/per_example.csv
- ANLI source and license: https://github.com/facebookresearch/anli (CC BY-NC 4.0)
