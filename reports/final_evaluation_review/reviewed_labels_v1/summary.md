# Completed held-out label review

Recalculated from saved binary predictions; no model inference, training, threshold change or label substitution. Human review flags document user confirmation, not independent adjudication.

Evidence-sufficiency review occurred after predictions were available. The 39-case subset is a post-hoc sensitivity analysis, not a new independent test or proof of improved model accuracy. Retain the original 40-case result alongside it. Evaluated PyTorch checkpoint identity remains dependent on the original run log.

| Set | Correct (both models) | Accuracy | Macro-F1 | False PASS | False BLOCK |
|---|---|---:|---:|---:|---:|
| Original 40, one uncertain label | 35/40 | 87.5% | 0.8730 | 0 | 5 |
| 39 confirmed-evidence cases (post-hoc) | 35/39 | 89.7% | 0.8957 | 0 | 4 |

Uncertain: moz_para_04.
Remaining confirmed misses: moz_para_01, hci_para_03, col_neg_pass_03, hci_neg_pass_01.
Neither model improved relative to the other on either view. Original scores and data remain unchanged.
