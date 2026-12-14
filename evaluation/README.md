# Evaluation

Run from the project directory:

```powershell
.\venv\Scripts\python.exe evaluate_demo_models.py
```

The first completed run is preserved under `training_runs/frozen_challenge_v1`.
The script refuses to overwrite its report. It uses locally cached models and
does not call Gemini, train, tune thresholds, or change the running server.

## What this measures

48 assistant-authored evidence/claim pairs, eight contexts, with 24 PASS and
24 BLOCK labels. Categories cover sale/loan roles, negation, numbers, attribution,
conditional reasoning, multiple sentences, and technical paraphrases. The
three-way labels are collapsed to entailment=PASS, neutral/contradiction=BLOCK.
All models use a fixed 0.5 entailment threshold, CPU, two compute threads,
batch size one, no input truncation, and three warm-up calls.

The script scans local JSONL files for exact context reuse. This does not
establish absence of semantic overlap, unseen pretraining data, or template
similarity. Several reasoning patterns were already explored during development.
The examples within a context are correlated. These scores describe this small
challenge set; they are not population accuracy or an independent benchmark.

## Review and reporting

1. Ask a teammate to review `frozen_challenge_v1/label_review.csv`, preferably
   before viewing the prediction report. Record keep/change/exclude and notes.
2. Preserve the original labels and report. If labels need correction, create
   a versioned evaluation and document corrections before comparing results.
3. Read `summary.md` and `errors.csv` in the run directory. A false PASS means
   an unsupported claim was allowed; a false BLOCK means supported text was blocked.
4. Keep this evaluation out of training. Once used for model tuning, describe it
   as development data and use a separate reviewed test for final claims.

Latency includes tokenization and model execution for a single evidence/claim
pair. It excludes PDF extraction, retrieval, multiple claims, Gemini, networking,
and HTTP concurrency. p95 is descriptive over only 48 measurements. This does
not establish a P99 service latency target. Architecture and backend both differ
between some models, so their latency comparison does not isolate fine-tuning.

A final system evaluation also needs new PDF questions with human-selected
supporting pages. Measure retrieval success separately from classification;
correct classification cannot recover evidence that was never retrieved.
