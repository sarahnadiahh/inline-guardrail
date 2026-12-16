# Current project state

This repository contains application code, training/preparation scripts, evaluation
tools, tests, and documentation. Local model weights, lecture documents, extracted
datasets, review CSVs, API keys, and generated experiment reports are excluded.
A fresh clone therefore needs dependencies, model artifacts, and permitted local
data before all workflows can run. Local experiment launchers reference their
documented artifact directories; those directories are not supplied by Git.

## Demo

The default/native checkpoint is `training_runs/deberta_voice_run1/model`.
Its verified variable-length ONNX FP32 export is
`training_runs/deberta_voice_run1/optimized/deberta_fp32.onnx`, with tokenizer and
`verification.json` alongside it. Run `start_deberta_optimized_demo.ps1` once these
local artifacts exist. INT8 was tested and rejected because of accuracy loss.
The API requires the tokenizer and ONNX paths configured by its launcher.

The latest local presentation demo uses the experimental retained ANLI candidate:
`start_candidate_demo.ps1` applies `docker-compose.candidate.yml`, mounting
`training_runs/deberta_anli_replay_retained_run1/optimized` read-only. Its export
must pass `verification.json` checks first. `restore_default_demo.ps1` returns
Docker to the default checkpoint. The candidate improved the reviewed 48-pair
lecture comparison from 36/48 to 41/48 but introduced three false PASSs and
reduced ANLI BLOCK recall. This is an experimental local activation, not approval
under the original primary selection rule. Earlier latency benchmarks describe
the default checkpoint. Model artifacts remain local and are not supplied by Git.
Run `docker compose build guardrail-api` after pulling code updates before the
candidate launcher, which reuses the built image. The Google Search workflow
preserves source-listed title punctuation and distributes dated appearance lists
into individual claims. Incorrect-year acceptance remains a known model weakness.

Copy `.env.example` to `.env` and supply your own Gemini settings for generation.
Never commit `.env` or API credentials. Manual PDF checks do not call Gemini.
Google Search access has separate tier/quota requirements from text generation.

## Earlier lecture training pilot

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
