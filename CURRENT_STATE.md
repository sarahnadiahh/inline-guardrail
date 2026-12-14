# Current project state

This repository contains application code, training/preparation scripts, evaluation
tools, tests, and documentation. Local model weights, lecture documents, extracted
datasets, review CSVs, API keys, and generated experiment reports are excluded.
A fresh clone therefore needs dependencies, model artifacts, and permitted local
data before all workflows can run. Local experiment launchers reference their
documented artifact directories; those directories are not supplied by Git.

## Demo

The current selected checkpoint is `training_runs/deberta_voice_run1/model`.
Its verified variable-length ONNX FP32 export is
`training_runs/deberta_voice_run1/optimized/deberta_fp32.onnx`, with tokenizer and
`verification.json` alongside it. Run `start_deberta_optimized_demo.ps1` once these
local artifacts exist. INT8 was tested and rejected because of accuracy loss.
The application default remains `nli-fast`; the launcher selects optimized
fine-tuned DeBERTa explicitly.

Copy `.env.example` to `.env` and supply your own Gemini settings for generation.
Never commit `.env` or API credentials. Manual PDF checks do not call Gemini.
Google Search access has separate tier/quota requirements from text generation.

## Current training pilot

`prepare_lecture_domain_mix.py` prepares an audited local mixture, extending the
training-only teacher cache. It requires reviewed Haptics and Ideation CSV/data
plus the earlier prepared general NLI mixture. `train_lecture_domain.ps1` runs one
fixed pilot from pretrained DeBERTa, saving under
`training_runs/deberta_lecture_domain_run1`. It does not deploy a checkpoint or
score the test set. The currently serving checkpoint is independent of this run.

Haptics is training-only; Ideation is validation-only. The Tchaikovsky document
remains evaluation-only, but has already been scored. Repeated evaluation on it
is not a fresh final test. Some earlier datasets and launchers are retained for
reproducing historical experiments; they are not the selected production model.

## Evaluation status

`evaluate_demo_models.py` compares fixed-threshold models on local reviewed pairs.
`evaluate_pdf_workflow.py` checks passage retrieval separately from classification.
See `evaluation/README.md` for the evaluation procedure. Existing development
results do not establish broad accuracy or superiority to pretrained DeBERTa.
Warm sequential model timings are not HTTP P99 measurements. Concurrent API load
testing and the final report remain outstanding.
