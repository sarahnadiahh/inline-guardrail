# Start the ANLI experiment

## Retain rejected experiments and inspect thresholds

New training runs retain each epoch's model/tokenizer in `candidate_epoch_N/`,
even when the epoch fails checkpoint selection. `model/` remains the separately
selected checkpoint at threshold 0.5. Retaining a candidate does not activate it
or make it an approved model. Expect roughly 330 MB per epoch plus any selected
checkpoint. `--no-save-candidates` disables retention to save space. These are
inference weights, not full optimizer/resume states. Existing rejected runs
cannot be recovered retroactively if their weights were never saved.

Reports now contain support probabilities for **all** validation examples, not
only mistakes. After every epoch the script evaluates a fixed threshold grid
from 0.50 to 0.95 in steps of 0.05 plus 0.99, using validation labels only. It
prints a candidate threshold only when validation F1 improves over baseline and
the original BLOCK-recall floor is met. The full grid, false PASS/false BLOCK
counts, recommendation and checkpoint path are recorded in `report.json`.

This is diagnostic threshold analysis. The API and original checkpoint-selection
rule stay at 0.5; no calibration is applied automatically. A higher threshold
can reject more unsupported answers but also more correct ones. Validation
improvement is not a guarantee on unseen data. Freeze any chosen model and
threshold before one final evaluation on fresh held-out examples.

To reproduce the rejected v2 pilot while retaining its weights and scores:

```powershell
.\venv\Scripts\python.exe train_nli.py `
  --train training_data/anli_roles_v2/train.jsonl `
  --validation training_data/anli_roles_v2/validation.jsonl `
  --test training_data/anli_roles_v2/test.jsonl `
  --output training_runs/anli_roles_v2_run2 `
  --epochs 1 --skip-test
```

Only a tiny synthetic execution test has been run with these changes. The full
ANLI pilot has not been restarted automatically. Your run-3 demo is unchanged.

## Role error review and syntax-expansion pilot

The saved v1 model's errors were reviewed without more training. The review
files are in `training_runs/anli_roles_run1/`:

* `role_pair_review.csv`: correct/reversed claim pairs, source passages, old/new
  support scores, and a pending human-label-review column. Open it in Excel.
* `role_error_analysis.json`: correct-vs-reversed ranking counts by role family.
* `role_training_diagnostic.json`: predictions on the 240 role training pairs.

The v1 model ranked supported roles above reversed roles on 67/80 training
pairs but only 11/24 validation pairs (run 3: 13/24 validation pairs). At the
unchanged 0.5 threshold it falsely blocked 76/80 supported training claims and
17/24 supported validation claims. All neutral validation examples were blocked
correctly. This suggests weak transfer and a score-calibration issue, not simply
a shortage of neutral examples. Lowering a threshold cannot fix reversed
rankings. It does not prove that sentence form is the only cause.

`prepare_role_data_v2.py` creates `training_data/anli_roles_v2/`, adding training
coverage of active, passive, buyer/seller, lender/borrower and recipient/sender
wording. It contains 1500 ANLI plus 576 synthetic pairs (2076 total). There are
four source/claim variants per scenario; all variants share a group. Names and
complete source/claim wording still differ from validation. Labels remain
template-derived and are marked `human_reviewed: false`; inspect examples.

The 372-example validation, 300-example ANLI test and 48-example challenge are
copied byte-for-byte from v1 so the comparison distribution stays fixed. The
validation set has been inspected and is development data, not an untouched
final test. No gain has been established for v2. Original datasets/checkpoints
and your running run-3 demo remain unchanged.

After reviewing the CSV/data, start with **one epoch** rather than another long
three-epoch run:

```powershell
.\venv\Scripts\python.exe train_nli.py `
  --train training_data/anli_roles_v2/train.jsonl `
  --validation training_data/anli_roles_v2/validation.jsonl `
  --test training_data/anli_roles_v2/test.jsonl `
  --output training_runs/anli_roles_v2_run1 `
  --epochs 1 --skip-test
```

The pilot starts from the original pretrained checkpoint, keeps the recall
constraint and progress bars, and does not deploy automatically. Only proceed
with more training if the same validation comparisons justify it. Keep a fresh
lecture-slide set for final assessment. To regenerate v2 data, use
`python prepare_role_data_v2.py --output NEW_FOLDER`.

## Targeted role-reversal experiment

`prepare_role_data.py` creates a separate augmented dataset in
`training_data/anli_roles_v1/`. It preserves all existing datasets and
checkpoints. The default prepared counts are:

| Split | Original ANLI | Synthetic additions | Total |
| --- | ---: | ---: | ---: |
| Training | 1500 | 240 | 1740 |
| Validation | 300 | 72 | 372 |
| ANLI test | 300 | 0 | 300 |
| Separate role challenge | 0 | 48 | 48 |

The synthetic pairs cover sale/purchase, lending/borrowing, giving/receiving,
and sending/delivered receiving. Positive/contradictory pairs use the same
wording with participant roles reversed, avoiding a label-specific opening
phrase. Neutral statements add an unspecified color. Validation has different
names and source/claim templates. Hiring/teaching families are held out for a
separate transfer challenge. This remains a small template-generated diagnostic
dataset; it is not proof of generalization, and template/semantic shortcuts
remain possible. `human_reviewed` is false on every generated row.

Review `roles_train.jsonl` and `roles_validation.jsonl` for label correctness
before a serious run. The generator's unit tests check formatting, labels,
minimal-pair construction and overlap; they cannot prove every natural-language
inference label. Keep real lecture-slide examples for independent evaluation.

To run this experiment, stop the demo server and use a new run directory:

```powershell
.\venv\Scripts\python.exe train_nli.py `
  --train training_data/anli_roles_v1/train.jsonl `
  --validation training_data/anli_roles_v1/validation.jsonl `
  --test training_data/anli_roles_v1/test.jsonl `
  --output training_runs/anli_roles_run1 `
  --epochs 3 --skip-test
```

This restarts from the original pretrained NLI checkpoint using the mixed data;
it does not resume run 3. The safety-aware selection rule uses the new validation
set's baseline BLOCK recall. No model is deployed automatically. Do not compare
its mixed-validation F1 directly with run 3's ANLI-only F1: the evaluation
distribution changed. Compare on the same ANLI validation and role validation
pairs separately before deciding whether to keep a new checkpoint. Use the
challenge/fresh lecture tests after selecting your experiment, not to tune it.
The original reserved ANLI test is unchanged and should not guide more tuning.

The code can reproduce the data with `python prepare_role_data.py --output NEW_FOLDER`.
The manifest records synthetic provenance and the source ANLI test hash.

The official ANLI v1.0 archive has been downloaded and round 1 converted into
the project's training format. No new Python dependency was needed.

Prepared files in `training_data/anli_r1/`:

| File | Examples | Entailment | Contradiction | Neutral |
| --- | ---: | ---: | ---: | ---: |
| train.jsonl | 1500 | 500 | 500 | 500 |
| validation.jsonl | 300 | 100 | 100 | 100 |
| test.jsonl | 300 | 100 | 100 | 100 |

`manifest.json` records the source, archive SHA-256, seed, label mapping and
filter counts. These are seeded class-balanced subsets, not the full ANLI
benchmark or its original label distribution. The selected passages fit the
512-token input limit without truncation. Test/development/training assignments
are preserved; duplicate premises from higher-priority held-out splits are
removed from lower-priority splits. Exact premise hashes identify groups;
ANLI does not provide verified original-document identity in this conversion,
so this is premise-level overlap checking, not guaranteed document-level
independence. Similar or related passages can still occur.

## Run a first training experiment

### Updated checkpoint rule for the next experiment

New runs require improved validation macro-F1 **and** validation BLOCK recall
at least as high as the pretrained baseline. The effective floor is recorded
in the report and printed after validation. `--min-block-recall` can raise it.
This is a validation constraint, not a guarantee about deployment safety.

Use `--skip-test` for tuning runs. Test files are still read for the data-overlap
audit, but no test predictions/metrics are computed. Example next run:

```powershell
.\venv\Scripts\python.exe train_nli.py `
  --train training_data/anli_r1/train.jsonl `
  --validation training_data/anli_r1/validation.jsonl `
  --test training_data/anli_r1/test.jsonl `
  --output training_runs/anli_r1_run3 `
  --epochs 3 --skip-test
```

Do not overwrite run 1 or run 2. Under the new rule, run 2's recorded validation
metrics would favor epoch 2 over epoch 3, but that does not recreate epoch 2's
weights: its saved checkpoint was overwritten by epoch 3 during the old run.
The new rule applies to future training only. A small synthetic test validates
execution; no new full ANLI run has been started automatically.

The terminal now shows a progress bar for preparing each split, baseline
validation, every training epoch, validation after each epoch and final test
evaluation. Bars show completed examples/batches, percentage, elapsed time and
estimated time remaining. Training bars also show average loss so far. ETA is
approximate because batches have different token lengths. Phase announcements
also show model loading, checkpoint saving and report writing. Progress updates
after completed work; a single slow CPU batch can leave the display unchanged
temporarily. This is training progress, not an OS CPU-utilization monitor.

No extra argument is needed. Use `--no-progress` only when you prefer clean
redirected logs. Progress does not change checkpoint selection or improve model
quality by itself. Always choose a new output directory for a new run, for
example `--output training_runs/anli_r1_run2`, to preserve your first experiment.

You do not need to relabel these ANLI examples. In PowerShell from the project:

```powershell
.\venv\Scripts\python.exe train_nli.py `
  --train training_data/anli_r1/train.jsonl `
  --validation training_data/anli_r1/validation.jsonl `
  --test training_data/anli_r1/test.jsonl `
  --output training_runs/anli_r1_run1 `
  --epochs 1 --batch-size 4 --lr 0.000005
```

This starts real training. Your environment has CPU PyTorch, so it may take
substantial time. Stop the demo server first to reduce memory/CPU competition;
the training script does not require the API server. For larger experiments,
use a GPU environment with the same files/scripts and training dependencies.
On a new machine add `--allow-download` to fetch the pretrained model.

The script evaluates the original three-class NLI checkpoint on validation,
trains one epoch, and keeps a new checkpoint only if validation guardrail
macro-F1 improves. It then evaluates on the reserved test subset. Read
`training_runs/anli_r1_run1/report.json` when it finishes. If there is no
validation improvement, the pretrained baseline remains selected. No production
model, ONNX artifact or running mode is replaced automatically.

Avoid choosing hyperparameters based on test results. Keep validation for
development and a fresh lecture-slide set for final domain evaluation. Improvement
on ANLI does not imply improved PDF retrieval or lecture-slide accuracy.

For an audit without starting training, add `--audit-only` to the command.

## Try run 3 in the local demo

The experimental `nli-finetuned` mode loads your selected three-class run-3
checkpoint directly with PyTorch FP32 on CPU. It loads the checkpoint's matching
tokenizer and semantic label mapping. It does not export, quantize, retrain or
overwrite any model. Stop the current server with Ctrl+C and run:

```powershell
$env:GUARDRAIL_MODEL = "nli-finetuned"
.\venv\Scripts\python.exe -m uvicorn app:app
```

Refresh http://127.0.0.1:8000/ and confirm the status says
**Ready · nli-finetuned**. `/health` reports `backend: pytorch-fp32` and
`model_mode: nli-finetuned`. Guardrail responses also include the selected mode.
The default checkpoint is `training_runs/anli_r1_run3/model`. To select another
three-class local checkpoint, set `GUARDRAIL_CHECKPOINT` to its directory before
starting the server. Paths relative to the project root are supported. Missing
checkpoints or incompatible labels cause a startup error, not a fallback.

To return to the original optimized baseline, stop the server and restart with
`$env:GUARDRAIL_MODEL = "nli-fast"`. PyTorch is already installed in your virtual
environment; other installations require it in addition to the API requirements.
The existing Docker image is for ONNX serving. Using the experimental mode in a
container additionally requires PyTorch and a mounted checkpoint directory.
The trained files remain ignored by Git and are not copied into the image.

Expect different latency from ONNX INT8. This integration verifies that the
checkpoint can be served; it does not establish better lecture-slide accuracy.
Keep recording correct and incorrect cases rather than judging by one answer.

## Compare your saved checkpoint

Run the models on the same 300 reserved ANLI pairs:

```powershell
.\venv\Scripts\python.exe compare_verifiers.py --include-fp32-baseline
```

The comparison includes the actual `nli-fast` INT8 artifact, the original
pretrained FP32 model, and `training_runs/anli_r1_run1/model`. No model is
retrained or activated. It prints progress every 50 examples and writes
`training_runs/anli_r1_run1/comparison.json`, containing metrics and predictions
for every example. The optional FP32 baseline helps distinguish training effects
from differences introduced by INT8 export. This is an accuracy comparison;
it is not an equivalent-runtime or load benchmark.

Higher macro-F1 is useful, but inspect **false PASS** (unsupported claim accepted)
and **false BLOCK** (supported claim rejected) separately. The comparison uses
the same exact input pairs and 0.5 support threshold for every model. It does
not search the PDF or call Gemini; evidence retrieval is evaluated separately.

Next, collect human-reviewed slide examples with the demo's **Review this check**
controls and **Download test set**. Put the downloaded JSONL in the project
folder and run:

```powershell
.\venv\Scripts\python.exe compare_verifiers.py --data reviewed_slide_cases.jsonl --output training_runs/anli_r1_run1/lecture_comparison.json --include-fp32-baseline
```

Those labels must be judged against the saved passage, not another page. Known
diagnostic failures are useful but should not be described as an independent
final test. Keep final lecture documents separate from training and tuning.
Repeatedly selecting changes using the ANLI test results would also turn that
test into development data.

## Reproduce preparation

```powershell
.\venv\Scripts\python.exe prepare_anli.py --output training_data/anli_r1_new
```

It reuses the cached official ZIP. Defaults: round 1, seed 42, 1500/300/300 rows.
Other rounds require `--round 2` or `--round 3` and a distinct output folder.
The converter never extracts archive paths to disk. Raw data and prepared
subsets are excluded from Git; retain your manifest and cite the original
dataset in your report. The official ANLI dataset is licensed CC BY-NC 4.0.

Sources: https://github.com/facebookresearch/anli/
and https://huggingface.co/datasets/facebook/anli.


## Larger ANLI-only experiment

Run `./train_anli_larger.ps1` in PowerShell. This starts from the cached original
three-class PyTorch source of nli-fast, not an earlier fine-tuned checkpoint and
not the quantized ONNX file. The prepared R1 subset contains 4,500 training
examples, with 300 validation and 300 test examples. Seed and held-out sampling
match the original R1 preparation; validation/test identity is checked during
setup. Existing examples and experiments remain available.

One epoch uses batch size 4, learning rate 5e-6, dynamic padding, two CPU threads,
and progress bars. No per-epoch candidate copies are saved. A selected model is
saved only if validation macro-F1 improves over the source baseline without
reducing validation BLOCK recall. The output is training_runs/anli_r1_4500_run1.
Test scoring is skipped during development. The demo continues using nli-fast.

This experiment changes training sample count, not model architecture. More data
may help or hurt. The validation set has already guided experiments and is not
fresh final evidence. Compare a qualifying candidate against nli-fast and the
retained run 3 on identical validation examples before considering deployment.
Final claims need reserved evaluation and post-quantization measurements.
