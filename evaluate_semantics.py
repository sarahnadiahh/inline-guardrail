"""Small diagnostic suite, not a replacement for a held-out benchmark."""
import argparse
import json
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parent


def cases():
    groups = [
        ("The meeting starts at 10 AM.",
         ["The meeting begins at ten in the morning.", "The scheduled meeting start time is 10:00 AM."],
         ["The meeting starts at 3 PM.", "The meeting does not start at 10 AM."],
         "The meeting takes place in Room 204."),
        ("Maya bought the bicycle from Liam for 80 dollars.",
         ["Liam sold Maya a bicycle for $80.", "Maya paid eighty dollars for the bicycle."],
         ["Liam bought the bicycle from Maya for 80 dollars.", "Maya bought the bicycle for 800 dollars."],
         "The bicycle Maya bought is red."),
        ("The library is closed on Sundays and opens at 9 AM on Mondays.",
         ["You cannot visit the library on Sunday because it is closed.", "On Monday, the library opens at nine in the morning."],
         ["The library is open on Sundays.", "On Mondays the library opens at 9 PM."],
         "The library has free parking."),
        ("All twelve packages arrived on Tuesday. None were damaged.",
         ["Twelve undamaged packages were delivered on Tuesday.", "Not a single package was damaged."],
         ["Some packages were damaged.", "All twelve packages arrived on Thursday."],
         "The packages contained books."),
        ("Nora is taller than Ben. Ben is taller than Alex.",
         ["Ben is shorter than Nora.", "Alex is shorter than Nora."],
         ["Ben is taller than Nora.", "Alex is taller than Ben."],
         "Nora is older than Alex."),
        ("The train departs from Busan at 14:00 and arrives in Seoul at 17:00.",
         ["The train leaves Busan at two in the afternoon.", "Seoul is the train's destination, with arrival at 5 PM."],
         ["The train departs from Seoul at 14:00.", "The train arrives in Seoul at 19:00."],
         "The train ticket costs 50000 won."),
    ]
    result = []
    for index, (context, paraphrases, contradictions, unsupported) in enumerate(groups):
        for category, responses, label in [
            ("exact", [context], 0),
            ("paraphrase", paraphrases, 0),
            ("contradiction", contradictions, 1),
            ("unsupported", [unsupported], 1),
        ]:
            for response in responses:
                result.append(dict(group=f"diagnostic-{index}", category=category,
                                   context=context, response=response, label=label))
    return result


def evaluate(predict, examples):
    counts = defaultdict(lambda: [0, 0])
    rows = []
    for example in examples:
        probabilities = predict(example["context"], example["response"])
        predicted = int(probabilities[1] > probabilities[0])
        correct = predicted == example["label"]
        category = example.get("category", "other")
        counts[category][0] += int(correct)
        counts[category][1] += 1
        rows.append({**example, "predicted": predicted,
                     "pass_probability": float(probabilities[0]), "correct": correct})
    for category, (correct, total) in sorted(counts.items()):
        print(f"{category:15} {correct}/{total}")
    print(f"Total: {sum(row['correct'] for row in rows)}/{len(rows)}")
    for row in rows:
        if not row["correct"]:
            print(f"FAIL [{row.get('category')}] {row['response']} "
                  f"(PASS probability {row['pass_probability']:.3f})")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["onnx", "pytorch", "nli", "nli-onnx"], default="onnx")
    parser.add_argument("--model", type=Path, default=ROOT / "guardrail_model")
    parser.add_argument("--onnx", type=Path, default=ROOT / "guardrail_finetuned_phase5_int8.onnx")
    parser.add_argument("--data", type=Path, help="Optional held-out JSONL with context, response, label")
    parser.add_argument("--output", type=Path, default=ROOT / "semantic_results.json")
    args = parser.parse_args()
    from transformers import AutoTokenizer
    source = "cross-encoder/nli-distilroberta-base" if args.backend == "nli" else args.model
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    if args.backend in ("onnx", "nli-onnx"):
        import numpy as np
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        model = ort.InferenceSession(str(args.onnx), options, providers=["CPUExecutionProvider"])
        def predict(context, response):
            inputs = tokenizer(context, response, max_length=512, padding="max_length",
                               truncation="only_first", return_tensors="np")
            logits = model.run(None, {i.name: inputs[i.name] for i in model.get_inputs()})[0][0]
            expected = 3 if args.backend == "nli-onnx" else 2
            if logits.shape != (expected,):
                raise ValueError(f"Expected {expected} logits, got {logits.shape}")
            scores = np.exp(logits - logits.max())
            probabilities = scores / scores.sum()
            if args.backend == "nli-onnx":
                # cross-encoder/nli-distilroberta-base: contradiction, entailment, neutral.
                return [probabilities[1], probabilities[0] + probabilities[2]]
            return probabilities
    else:
        import torch
        from transformers import AutoModelForSequenceClassification
        torch.set_num_threads(2)
        model = AutoModelForSequenceClassification.from_pretrained(source, local_files_only=True).eval()
        if args.backend == "nli":
            entailment = [int(i) for i, label in model.config.id2label.items() if label.lower() == "entailment"]
            if len(entailment) != 1:
                raise ValueError("Cannot identify the entailment label from the model config")
        def predict(context, response):
            inputs = tokenizer(context, response, max_length=512, padding="max_length",
                               truncation="only_first", return_tensors="pt")
            with torch.no_grad():
                probabilities = model(**inputs).logits.softmax(-1)[0].tolist()
                if args.backend == "nli":
                    supported = probabilities[entailment[0]]
                    return [supported, 1 - supported]
                return probabilities
    examples = cases() if args.data is None else [json.loads(line) for line in args.data.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not examples or any(row.get("label") not in (0, 1) for row in examples):
        raise ValueError("Need nonempty data with labels 0=PASS, 1=BLOCK")
    rows = evaluate(predict, examples)
    args.output.write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
