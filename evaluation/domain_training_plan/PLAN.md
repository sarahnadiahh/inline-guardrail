# Lecture verification improvement plan

The current checkpoint and all original evaluation reports remain unchanged.

## Existing data

See `data_audit.json` and `available_slide_pairs.csv` for the inventory of the
two previously reviewed slide diagnostic datasets. These familiar documents
are development material. If used in training, their previous diagnostic
scores must no longer be described as held-out evaluation.

## Data collection

Collect additional permitted lecture PDFs. Allocate whole documents to training,
validation, and final testing before writing examples. Aim for at least three
documents in each partition when possible; this is a practical starting point,
not a statistical guarantee. Keep topics diverse. Do not split adjacent pages of
one deck between partitions. Near-duplicate slides also belong together.

For each selected passage, review directional entailment, contradiction, and
insufficient-information examples. Include meaning-preserving paraphrases and
hard negatives that mention the same topic without supplying the claimed fact.
Retain original excerpts and physical PDF page numbers. Check that a supposed
neutral claim is not stated on another page if evaluating document-level support.

## Experiment

Start from cached pretrained DeBERTa. Mix reviewed slide training pairs with
general NLI examples. Use one small-learning-rate pilot, fixed seeds, the existing
paraphrase guard, and checkpoint selection on validation documents only. Consider
the existing teacher preservation procedure; human labels override the teacher.
Do not sweep repeated experiments against the final test.

Compare pretrained, current fine-tuned, and candidate models with the same
token limits, threshold policy and examples. Use paired predictions to identify
regressions. For latency comparisons, use the same backend where possible.
Keep retrieval settings fixed while comparing classifier checkpoints.

Report macro-F1, PASS recall, BLOCK recall, false PASS, false BLOCK, sample counts,
and results per document. Separately measure retrieval and evidence validity.
Do not claim improvement from a small aggregate F1 increase alone. Check that
it generalizes across documents without increasing missed unsupported claims.

The old 48-example challenge and familiar PDF tests remain regression checks;
they cannot certify independent improvement after their failures guide training.
Do not replace the serving checkpoint until a candidate meets the declared
validation criteria and passes regression checks. Final test failures are reported,
not used to select another candidate on that same test.
