# Review meaning before testing predictions

Open `evaluation/meaning_controls_v1/review.csv`. These 12 assistant-authored
development controls bypass PDF extraction and retrieval, so they target
interpretation. They are not fresh independent evaluation or training data.

Judge each response using only its context:

- `entailment`: the context establishes the claim (expected PASS).
- `contradiction`: the context conflicts with the claim (expected BLOCK).
- `neutral`: the context does not establish or rule out the claim (expected BLOCK).

Correct `nli_label` if needed. Use `review_decision=exclude` for an ambiguous or
unusable pair and explain it in `notes`. Mark `human_reviewed=TRUE` only after
checking the label. Do not consult model predictions to choose a gold label.

Important distinctions:

- Actual user research does not prove that a persona is one actual individual.
  Without an explicit definition of a fictional persona, that identity assertion
  is unestablished, not necessarily contradicted.
- A visit to Paris does not establish current residence. It also does not rule
  out residence or a visit in another year.
- A possible June launch does not establish a definite June launch. A statement
  that the date has already been confirmed directly conflicts with no confirmed
  date; a statement about what will eventually happen remains unestablished.

After review, freeze the labels and compare raw/current/list-marker evidence
representations using the same checkpoint and threshold. Negative decisions
must be checked alongside paraphrase acceptance. Keep observed failures and
newly authored controls labelled as development evidence in the project report.
