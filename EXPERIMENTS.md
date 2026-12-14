# Research experiments and checkpoint scope

The production demo and research experiments use different artifacts. Starting
the demo does not activate the newest training run.

| Artifact | Role |
|---|---|
| `training_runs/deberta_voice_run1/optimized/deberta_fp32.onnx` | Verified FP32 ONNX model packaged for the demo and Docker benchmark |
| `training_runs/deberta_lecture_domain_run1/model` | Lecture-domain checkpoint used in the original 40-pair comparison |
| `training_runs/deberta_hard_meaning_pilot_run1/model` | Source checkpoint for the recent numeric learning experiments |

Weights, review datasets, downloaded caches, OCR images and detailed predictions
remain local. They are intentionally excluded from Git. Experiment scripts need
the referenced local inputs and are not a model download or a turnkey pipeline
for a fresh clone. See README for demo prerequisites.

## Recent findings

- On the known 40-pair development comparison, the pretrained and lecture-domain
  fine-tuned checkpoints produced identical binary decisions: 35/40. One source
  passage was later judged insufficient; the post-hoc 39-case subset is a
  separate reporting scope, not a new model improvement.
- The corrected Beethoven development set scored 24/24 for both pretrained and
  current experimental-source models. The original inputs scored 22/24; restoring
  a literal subject heading fixed two cases. This was an evidence-preparation
  correction after failure inspection, not a fine-tuning gain.
- In the complete Beethoven retrieval workflow, the existing method scored
  22/24. Sentence-boundary candidates scored 20/24; boundary candidates plus
  manually annotated headings scored 22/24 with different errors. Neither
  replacement was deployed.
- On 36 reviewed Chopin/Russian-composer development cases, the existing workflow
  scored 32/36 with zero false PASS decisions. The boundary prototype scored
  33/36 but introduced one false PASS, so it remained offline.
- Shinhallyu was extracted using a separate Windows OCR experiment and reviewed
  as development validation only. Its 18 numeric cases scored 13/18 for the
  pretrained model and 14/18 for the current experimental source checkpoint.
  This small result does not establish general superiority.
- A 160-step event-number pilot remained at 14/18 and lost two source-correct
  regression decisions. A broader 240-step pilot with 90 additional reviewed
  WANLI contexts scored 13/18. Neither checkpoint qualified for activation.
- In-memory fitting on the 90 WANLI examples improved training decisions from
  67/90 to 72/90 with two trainable encoder layers, but Shinhallyu fell to 13/18.
  Unfreezing six encoder layers reached 72/90 sooner and also scored 13/18 on
  Shinhallyu, triggering the predeclared regression stop rule. No fitted weights
  from these diagnostics were saved.

These are repeatedly inspected development findings, not independent final-test
accuracy. The Democratization PDF remains reserved. Published numerical labels
were reviewed; one WANLI contradiction label was changed by the user to neutral
because a publication year was unspecified. Published labels and review hashes
remain in local provenance records.

## Tools

`train_nli.py` provides three-class supervision, optional teacher preservation,
layer freezing, focused training subsets, context contrasts, progress bars and
bounded training runs. Checkpoint selection uses development metrics and
regression requirements; it does not automatically deploy accepted weights.

`prepare_*` and `freeze_*` scripts preserve draft/review versions and check input
provenance. Several refer to original local PDF locations. Review and configure
those paths before using them on another machine. Do not fill human-review flags
automatically or use model disagreement as a reason to change a label.

`diagnose_*`, `audit_*`, `compare_*`, and `evaluate_*` scripts separate training
fit, verification, passage selection, and workflow behaviour. The new
`experimental_pdf_passages.py` is an offline prototype; the demo continues to use
`pdf_evidence.py`.

Useful focused checks (no real Gemini calls):

```powershell
.\venv\Scripts\python.exe -m unittest test_train_nli test_train_layer_freezing test_focused_training test_context_contrast_training test_experimental_pdf_passages test_api_nli_mapping test_restored_demo_routes
```

## Data sources

WANLI: https://huggingface.co/datasets/alisawuffles/WANLI (CC BY 4.0).
The broader numeric draft used the cached official training split, excluding
connected seed/context components touching the official test split or locally
prepared examples. Exact/group exclusions cannot prove absence from a base
model's pretraining or eliminate all semantic overlap.

EQUATE was investigated as a quantitative NLI evaluation benchmark and was not
added to training: https://github.com/AbhilashaRavichander/EQUATE.
