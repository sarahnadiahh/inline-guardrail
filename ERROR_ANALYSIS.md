# Mentor feedback: isolate failures before changing the model

Run `python prepare_error_analysis.py` once in the project environment to create
`evaluation/error_analysis_v1/review.csv`. The local review contains lecture
excerpts and stays excluded from Git. Original reports and checkpoints stay intact.

## Start with four cases

1. `pdf-003`: icons definition. In the original run the verdict passed while the
   annotated definition page was rejected. Check whether the *accepted passage*
   establishes the definition; do not judge the verdict alone.
2. `analysis-021`: multimodal topic coverage. Check page 3 and whether retrieval
   finds that page. A related mention on an eye-gaze page is weaker evidence.
3. `analysis-022`: multimodal versus shareable equivalence. A list containing both
   terms does not by itself prove that they mean exactly the same thing.
4. `analysis-023`: composer identity. Compare a literal focused opening passage
   against the longer page. This is a known context-sensitive model failure.

## What to fill in

Open each original PDF at the physical `reference_pages` (not necessarily the
printed slide number). Complete:

- `extraction_ok`: TRUE/FALSE after comparing source and extracted text. Look for
  missing words, lost negation, merged columns, headings, and diagram-only content.
- `gold_passage_to_review`: replace the full-page starting text with the smallest
  literal source passage that establishes support or contradiction. Keep the
  subject, negation, dates, qualifiers and any necessary preceding sentence.
  Do not paraphrase or add facts. For neutral claims, use the most relevant passage
  and confirm that it does not establish the extra detail.
- `gold_passage_confirmed`: TRUE after reviewing the selection and expected label.
- `suggested_nli_label`: entailment, contradiction, or neutral. Old BLOCK cases
  intentionally have this field blank: binary labels cannot identify the cause.
- `displayed_evidence_valid`: TRUE/FALSE/NOT_APPLICABLE for the *historical accepted
  evidence*. Correct PASS/BLOCK does not establish evidence correctness.
- `failure_stage`: extraction, retrieval, interpretation, evidence_selection,
  multiple, none, or uncertain. Use uncertain rather than guessing.
- `reviewer_notes`: explain why a passage supports, contradicts, or fails to
  establish the claim. Record any alternate correct page.
- `human_reviewed`: TRUE only after those judgments are complete.

The four added diagnostics have draft labels; correct them if the PDF warrants it.
The old 20 binary labels were reviewed previously, but extraction and evidence
validity judgments are new. Historical inference columns are not current results.

## Controlled experiment after review

Compare three conditions for each claim with the same fixed checkpoint/threshold:

1. **Human-selected gold passage only:** isolates interpretation with good evidence.
2. **Full annotated page:** tests sensitivity to headings and unrelated context.
3. **Retrieved passages:** tests the complete evidence-selection path.

Report retrieval candidate coverage separately from model-checked passages:
early exit can leave a retrieved passage untested. A gold page absent from checked
evidence does not necessarily mean retrieval missed it. Also distinguish absent
evidence from an alternate valid page; annotated page sets are not exhaustive.

If the focused gold passage fails, investigate classification/label ambiguity.
If it passes but the full page fails, investigate context construction. If both
pass but the relevant passage is missing from retrieval, investigate retrieval.
Multiple causes can coexist. Empty or unreadable documents need an explicit
unverified/error reason, not a claim of successful hallucination detection.

## Meaning controls

Use a separate manually reviewed synthetic group such as:

Context: `Aisha visited Paris in 2022.`

- `Aisha travelled to Paris in 2022.` -> entailment
- `Aisha currently lives in Paris.` -> neutral
- `Aisha visited Paris in 2023 instead of 2022.` -> contradiction
- `Aisha visited Paris to attend a conference.` -> neutral

Keep these as diagnostics, not independent final tests. A sentence saying someone
visited in 2022 does not exclude another visit in 2023; the `instead of` qualifier
is needed for that contradiction label. Never force a PASS using word overlap.

After one targeted fix, rerun the same reviewed conditions and count corrected
errors *and new regressions*. Only then decide whether another training run is
justified. No new data from these diagnostics should silently enter training.
