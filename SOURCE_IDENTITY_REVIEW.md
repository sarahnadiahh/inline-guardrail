# Contrastive source-versus-identity training draft

Open `training_data/source_identity_training_draft/review.csv`.
Review each response against only the supplied context. The contexts are invented
training scenarios, not claims about real people, patients or organisations.

The draft includes positive, contradictory and unknown claims. Importantly,
claims about real individuals must sometimes PASS when identity is explicitly
established. A model should not learn a shortcut such as "real person = BLOCK".
Other contexts establish real evidence sources but leave identity unknown;
neither real nor fictional identity can then be assumed.

Set `nli_label` to entailment, contradiction or neutral. Correct labels or wording
if needed. Use `review_decision=exclude` for unusable examples and explain why in
`notes`. Mark `human_reviewed=TRUE` after reviewing each pair. Do not choose labels
by looking at model scores. Suggestions are drafts, not automatic ground truth.

The 12 meaning diagnostics, prior challenge examples and validation contexts
remain reserved. Exact pair/context checks passed, but concepts were selected
after observing diagnostic failures, so later scores on those diagnostics remain
development results. No training mixture has changed. Before a new training run,
we need a separate reviewed validation set for this semantic distinction and
must retain the existing general/paraphrase regression requirements.
