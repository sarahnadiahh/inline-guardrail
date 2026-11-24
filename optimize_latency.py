"""Export cached NLI weights with variable sequence length and benchmark locally.

Development dependencies: torch, onnx. Existing model files are preserved.
"""
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from evaluate_semantics import cases

ROOT = Path(__file__).resolve().parent


def main():
    torch.set_num_threads(2)
    source = "cross-encoder/nli-distilroberta-base"
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        source, local_files_only=True, attn_implementation="eager"
    ).eval()
    fp32 = ROOT / "guardrail_nli_dynamic_fp32.onnx"
    dynamic = ROOT / "guardrail_nli_dynamic_int8.onnx"
    if not dynamic.exists():
        sample = tokenizer("The museum is open on Mondays.",
                           "The museum is closed on Mondays.", return_tensors="pt")
        torch.onnx.export(
            model, (sample["input_ids"], sample["attention_mask"]), str(fp32),
            input_names=["input_ids", "attention_mask"], output_names=["logits"],
            dynamic_axes={"input_ids": {0: "batch", 1: "sequence"},
                          "attention_mask": {0: "batch", 1: "sequence"},
                          "logits": {0: "batch"}},
            opset_version=17, dynamo=False, external_data=False,
        )
        quantize_dynamic(str(fp32), str(dynamic), weight_type=QuantType.QInt8,
                         op_types_to_quantize=["MatMul", "Gemm"])
    del model
    report = {}
    examples = cases()
    for name, path, padding in [
        ("fixed", ROOT / "guardrail_phase5_int8.onnx", "max_length"),
        ("dynamic", dynamic, False),
    ]:
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        sample = tokenizer(examples[0]["context"], examples[0]["response"],
                           max_length=512, padding=padding, truncation="only_first", return_tensors="np")
        inputs = {i.name: sample[i.name] for i in session.get_inputs()}
        for _ in range(3):
            session.run(None, inputs)
        latencies = []
        for _ in range(20):
            start = time.perf_counter()
            session.run(None, inputs)
            latencies.append((time.perf_counter() - start) * 1000)
        predictions = []
        for example in examples:
            encoded = tokenizer(example["context"], example["response"],
                                max_length=512, padding=padding, truncation="only_first", return_tensors="np")
            logits = session.run(None, {i.name: encoded[i.name] for i in session.get_inputs()})[0][0]
            probs = np.exp(logits - logits.max())
            probs /= probs.sum()
            predictions.append(int(probs[1] < 0.5))
        # Exercise variable input lengths, including the maximum supported length.
        if name == "dynamic":
            for length in [16, 64, 128, 512]:
                encoded = tokenizer("museum " * 600, "The museum is open.",
                                    max_length=length, padding="max_length",
                                    truncation="only_first", return_tensors="np")
                output = session.run(None, {i.name: encoded[i.name] for i in session.get_inputs()})[0]
                assert output.shape == (1, 3) and np.isfinite(output).all()
        report[name] = {
            "tokens": inputs["input_ids"].shape[1],
            "median_inference_ms": float(np.median(latencies)),
            "p95_inference_ms": float(np.percentile(latencies, 95)),
            "correct": sum(p == e["label"] for p, e in zip(predictions, examples)),
            "total": len(examples), "predictions": predictions,
        }
        print(name, report[name], flush=True)
    report["changed_verdicts"] = sum(a != b for a, b in zip(report["fixed"]["predictions"], report["dynamic"]["predictions"]))
    (ROOT / "latency_comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
