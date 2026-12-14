# Improve the fine-tuned verifier

Training now retains experimental per-epoch weights separately from the selected
model and records validation-only threshold diagnostics. See the first section
of ANLI_START.md. Retention/calibration diagnostics do not change the live API
threshold or automatically promote a rejected candidate.

This is a new experiment starting from the three-class pretrained NLI checkpoint,
not a repair to the old binary weights. The existing demo and model files stay
unchanged. Better accuracy is an experimental objective, not a promised result.

## First: label real examples

Open `training_data/format.example.jsonl`. Its three rows illustrate the format;
they are not sufficient training data. Each real row needs:

* `context`: the exact passage the model will see (use the cleaned model input
  exported from a reviewed demo case when applicable).
* `response`: one full factual claim to evaluate against that passage.
* `group`: the source document, such as `interfaces-lecture`. Use the same group
  for every page, paraphrase and counterexample from that document.
* `nli_label`: `entailment`, `contradiction` or `neutral`.

Use entailment when the passage supports the claim, contradiction when the
passage conflicts with it, and neutral when it does not provide enough evidence.
For example, a source giving library hours does not establish membership prices:
the price claim is neutral, not automatically contradiction.

Your browser's Download test set export has binary `label` values. Add a human-
reviewed `nli_label` to each row before training. PASS generally maps to
entailment, but BLOCK alone does not distinguish neutral and contradiction.
Review labels against the selected passage, not a different page or world
knowledge. A claim supported elsewhere in the PDF may be neutral relative to
the selected passage. Fix evidence selection rather than assigning a false
entailment label. Include realistic slide fragments as well as clean prose.

Begin by reviewing 30–50 pairs to check labeling consistency. For a meaningful
pilot, collect hundreds of varied pairs; there is no sample count that guarantees
success. Include faithful paraphrases, near-identical contradictions, unsupported
details, abbreviations, roles, numbers and negation. Have a teammate check labels.

## Separate documents before splitting

Create `training_data/train.jsonl`, `validation.jsonl`, and `test.jsonl`.
Assign entire source documents to one split before creating variants. Aim for
roughly 70/15/15 where practical, with all three labels in each split. Use several
documents per split; do not split one slide deck's pages across these files.
Validation guides checkpoint selection; the final test is for reporting.
Examples used to diagnose/tune the current pipeline should be a diagnostic set,
not presented as a fresh final test.

The base model was already trained on SNLI and MultiNLI, according to its model
card: https://huggingface.co/cross-encoder/nli-distilroberta-base. Those datasets
should not be called guaranteed-unseen final evaluation data for this project.

Audit your files before loading any model:

```powershell
.\venv\Scripts\python.exe train_nli.py --train training_data/train.jsonl --validation training_data/validation.jsonl --test training_data/test.jsonl --audit-only
```

The audit rejects missing labels, binary-only labels, duplicate pairs, source
document overlap and duplicate contexts with renamed document IDs. It cannot
detect every semantic duplicate or incorrectly assigned document group.

## Run the training experiment

Your current virtual environment already has the training dependencies. For a
new environment, install `requirements-training.txt`. A GPU is preferable for a
larger run; this script also works on CPU.

```powershell
.\venv\Scripts\python.exe train_nli.py --train training_data/train.jsonl --validation training_data/validation.jsonl --test training_data/test.jsonl --output training_runs/nli_v2 --epochs 3 --batch-size 4 --lr 0.000005
```

It starts from cached `cross-encoder/nli-distilroberta-base` weights. On a new
machine such as Colab, add `--allow-download` to permit a model download.
The script reads the semantic label mapping from the model config, preserves the
three-class head, uses dynamic padding, clips gradients, and rejects input pairs
over 512 tokens rather than silently truncating evidence. It does not overwrite
the original model, change the running API, or export ONNX automatically.

Checkpoint selection uses validation guardrail macro-F1 with a validation BLOCK
recall floor equal to the pretrained baseline (or a higher requested floor).
A trained checkpoint
is saved in `training_runs/nli_v2/model` only when it improves that validation
metric over the pretrained baseline while meeting the recall floor. If none qualifies, the baseline is retained
as the selected model and no retrained checkpoint is promoted. This avoids
assuming that training necessarily helps, but validation improvement still does
not guarantee test improvement.

After selection, `training_runs/nli_v2/report.json` compares the baseline and
selected model on the reserved test data, with precision, recall, F1, accuracy
and misclassified examples. Inspect false PASS and false BLOCK errors separately.
Both binary guardrail and three-class NLI metrics are reported. A run directory
cannot be reused accidentally; choose a new output path for each experiment.

Only after a meaningful evaluation should you export the chosen model to ONNX,
quantize, compare pre/post-export accuracy and latency, and add a new serving
mode. Keep nli-fast as the pretrained optimized baseline. Its binary decision
uses entailment probability versus contradiction+neutral; this training script
uses the same 0.5 support threshold. Score differences can still arise from
quantization, padding and export, so compare the final artifacts too.

The prototype script has data/metric unit tests and a tiny synthetic CPU smoke
run. The smoke run verifies code execution, not model quality. No real-data
retraining has been performed or deployed yet.
