# Testing meaning rather than wording

## Faster inference for short inputs

The `nli-fast` mode uses a separately exported variable-length NLI INT8 model.
It tokenizes only the actual context/response length, up to the same 512-token
limit. The original exports require padding every request to 512 tokens.

Stop the server and restart from PowerShell:

```powershell
$env:GUARDRAIL_MODEL = "nli-fast"
.\venv\Scripts\python.exe -m uvicorn app:app
```

Measured locally over 20 warmed-up inference runs for one 18-token pair:
fixed-length median 398.65 ms, variable-length median 7.50 ms (P95 525.97 vs
8.79 ms). These are model-only measurements, not HTTP response times or load
test guarantees. Three direct API-handler checks measured 18.52–21.00 ms.
Longer inputs require more computation. `--reload` is useful for development;
omit it for benchmarks.

The dynamic export was exercised at 16, 64, 128, and 512 tokens. Its diagnostic
score was 28/36 versus 29/36 for the original fixed-length INT8 model. One
prediction changed: the library's 9 AM versus 9 PM contradiction became PASS.
Quantized outputs can change with sequence length; this mode improves speed,
not semantic accuracy. Keep the original `nli` mode for comparisons.

The generated artifact is `guardrail_nli_dynamic_int8.onnx`; original artifacts
remain available. To reproduce the export and benchmark using locally cached
`cross-encoder/nli-distilroberta-base` weights:

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements-optimize.txt
.\venv\Scripts\python.exe optimize_latency.py
```

The script writes `latency_comparison.json`. Development/export dependencies
are separate from serving requirements. The Docker build now also expects the
generated dynamic INT8 artifact; generate it before building the image. Select
it in a container with `-e GUARDRAIL_MODEL=nli-fast`.

The project contains two usable ONNX models. `binary` is the existing fine-tuned
two-class model; `nli` is the original three-class NLI model. The default remains
`binary` so existing experiments remain reproducible. No weights were retrained
or overwritten in this change.

## Try the better paraphrase baseline

Stop the current server with Ctrl+C. In PowerShell, from this project folder:

```powershell
$env:GUARDRAIL_MODEL = "nli"
.\venv\Scripts\python.exe -m uvicorn app:app --reload
```

Visit http://127.0.0.1:8000/docs and use the same endpoint. The response now
includes `model_mode`, which should be `nli`. For this model, PASS probability is
entailment probability. BLOCK probability is contradiction plus neutral
(insufficient evidence) probability. Neutral must not be ignored.

To return to the existing model, stop the server and restart after setting:

```powershell
$env:GUARDRAIL_MODEL = "binary"
```

Docker includes both models; select the alternative with `-e GUARDRAIL_MODEL=nli`.

## Reproduce the diagnostics

```powershell
.\venv\Scripts\python.exe evaluate_semantics.py --output semantic_results.json
.\venv\Scripts\python.exe evaluate_semantics.py --backend nli-onnx --onnx guardrail_phase5_int8.onnx --output semantic_results_nli_onnx.json
```

Measured on 36 hand-written English diagnostic examples:

| Category | Fine-tuned binary INT8 | Original NLI INT8 |
| --- | --- | --- |
| Exact copies | 6/6 | 6/6 |
| Meaning-preserving paraphrases | 1/12 | 7/12 |
| Contradictions | 11/12 | 10/12 |
| Unsupported details | 6/6 | 6/6 |
| Total | 24/36 | 29/36 |

This suite diagnoses a problem; it is too small to estimate production accuracy.
It includes numeric formatting, role reversal, negation, and relational inference.
Both models still fail reversed-route and buyer/seller examples. NLI also fails
several time paraphrases and comparative statements. Its improved acceptance of
paraphrases comes with one additional missed contradiction in this suite.

The PyTorch fine-tuned checkpoint also accepted only 1/12 paraphrases (24/36
overall), so this weakness is present before quantization.
Do not assume quantization caused a weakness that already occurs before export.
The NLI tokenizer vocabulary and special tokens match the local tokenizer assets.

## Improve training next

1. Collect manually reviewed groups of context/response examples. Each group
   should contain several faithful paraphrases, near-identical contradictions,
   and unsupported claims. Include numbers, entities, negation, and role reversals.
2. Split by source document/context before augmentation. Keep all paraphrases and
   counterexamples from a source in the same split; otherwise scores can leak.
3. Mix these examples with the original training data. The notebooks currently
   use only 800 source rows for training and replace the original NLI classifier
   head. Compare that approach with preserving the three-class NLI task and
   adding entailment, contradiction, and neutral training examples.
4. Select epochs and thresholds on validation data. Keep an independent test set
   and this diagnostic suite out of training. Measure paraphrase acceptance and
   contradiction/unsupported recall separately rather than accuracy alone.
5. Export the selected checkpoint with matching tokenizer assets and explicit
   labels. Re-evaluate the exported INT8 model before changing the API default.

For a larger independently reviewed test set, supply JSONL to the evaluator:

```json
{"group":"source-1","category":"paraphrase","context":"The cafe closes at 6 PM.","response":"The cafe shuts at six in the evening.","label":0}
```

Labels are `0=PASS`, `1=BLOCK`. Run with `--data path/to/test.jsonl` in addition
to the model arguments above. Reports contain the source text and predictions;
use non-sensitive test data when sharing them.
