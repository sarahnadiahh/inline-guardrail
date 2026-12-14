import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score, recall_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def parse_label(raw) -> int:
    """Normalizes ground-truth labels to binary: 1 = PASS (entailed), 0 = BLOCK."""
    if isinstance(raw, bool):
        return int(raw)
    val = str(raw).strip().lower()
    if val in {"1", "pass", "entailment", "entailed", "supported", "true"}:
        return 1
    if val in {"0", "block", "contradiction", "neutral", "unsupported", "refuted", "false"}:
        return 0
    raise ValueError(f"Unrecognized label value: {raw!r}")


def load_dataset(file_path: Path) -> list[dict]:
    """Loads held-out evaluation pairs from .jsonl, .json, or .csv."""
    suffix = file_path.suffix.lower()
    if suffix == ".jsonl":
        with file_path.open("r", encoding="utf-8") as f:
            raw_rows = [json.loads(line) for line in f if line.strip()]
    elif suffix == ".json":
        with file_path.open("r", encoding="utf-8") as f:
            raw_rows = json.load(f)
    elif suffix == ".csv":
        with file_path.open("r", encoding="utf-8-sig") as f:
            raw_rows = list(csv.DictReader(f))
    else:
        raise ValueError(f"Unsupported file format: {suffix}. Use .jsonl, .json, or .csv")

    records = []
    for idx, row in enumerate(raw_rows):
        evidence = (
            row.get("evidence")
            or row.get("passage")
            or row.get("context")
            or row.get("premise")
        )
        claim = (
            row.get("claim")
            or row.get("response")
            or row.get("hypothesis")
        )
        if evidence is None or claim is None or "label" not in row:
            raise KeyError(
                f"Row {idx} missing required fields. Expected evidence/context, claim/response, and label."
            )
        records.append(
            {
                "id": row.get("id", f"ex_{idx:04d}"),
                "slice": str(row.get("slice") or row.get("source") or "general"),
                "evidence": str(evidence).strip(),
                "claim": str(claim).strip(),
                "label": parse_label(row["label"]),
            }
        )
    return records


def resolve_pass_index(config, override_idx: int | None = None) -> int:
    """Finds the logit index corresponding to Entailment / PASS from model config."""
    if override_idx is not None:
        return override_idx
    id2label = getattr(config, "id2label", {}) or {}
    for idx, name in id2label.items():
        lowered = str(name).lower()
        if "entail" in lowered or "pass" in lowered or "support" in lowered:
            return int(idx)
    raise ValueError(
        f"Could not auto-detect entailment/PASS index from id2label={id2label}. "
        "Pass --baseline-pass-idx or --finetuned-pass-idx explicitly."
    )


@torch.inference_mode()
def predict_scores(
    model_path: str,
    records: list[dict],
    batch_size: int = 32,
    max_length: int = 512,
    pass_idx_override: int | None = None,
    device: str = "cpu",
) -> tuple[np.ndarray, dict]:
    """Runs PyTorch FP32 inference and returns Entailment/PASS probabilities."""
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path, torch_dtype=torch.float32
    ).to(device)
    model.eval()

    pass_idx = resolve_pass_index(model.config, pass_idx_override)
    id2label = getattr(model.config, "id2label", {})
    probs_list = []

    for start in range(0, len(records), batch_size):
        batch = records[start : start + batch_size]
        encoded = tokenizer(
            [r["evidence"] for r in batch],
            [r["claim"] for r in batch],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)

        logits = model(**encoded).logits
        probs = torch.softmax(logits, dim=-1)[:, pass_idx].cpu().numpy()
        probs_list.append(probs)

    meta = {"pass_idx": pass_idx, "id2label": id2label}
    return np.concatenate(probs_list, axis=0), meta


def compute_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict:
    """Computes binary PASS/BLOCK metrics matching checkpoint selection criteria."""
    y_pred = (probs >= threshold).astype(int)
    # Confusion matrix with labels=[0 (BLOCK), 1 (PASS)]
    # tn = true BLOCK predicted BLOCK
    # fp = true BLOCK predicted PASS  -> False PASS (leaked hallucination)
    # fn = true PASS predicted BLOCK  -> False BLOCK (false alarm)
    # tp = true PASS predicted PASS
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    correct = int(tn + tp)
    total = int(len(y_true))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    block_recall = float(recall_score(y_true, y_pred, pos_label=0, zero_division=0))
    pass_recall = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))

    return {
        "y_pred": y_pred,
        "correct": correct,
        "total": total,
        "accuracy": correct / total if total else 0.0,
        "macro_f1": macro_f1,
        "block_recall": block_recall,
        "pass_recall": pass_recall,
        "false_pass": int(fp),
        "false_block": int(fn),
    }


def exact_mcnemar_pvalue(base_correct: np.ndarray, ft_correct: np.ndarray) -> tuple[int, int, float]:
    """Two-sided exact McNemar test comparing paired binary correctness."""
    # b = baseline right, fine-tuned wrong (regressions)
    # c = baseline wrong, fine-tuned right (improvements)
    b = int(np.sum(base_correct & ~ft_correct))
    c = int(np.sum(~base_correct & ft_correct))
    n = b + c
    if n == 0:
        return b, c, 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    p_value = min(1.0, 2.0 * tail)
    return b, c, p_value


def main():
    parser = argparse.ArgumentParser(
        description="Compare pretrained DeBERTa-v3-small vs fine-tuned checkpoint on held-out pairs."
    )
    parser.add_argument(
        "--test-file",
        type=Path,
        required=True,
        help="Path to held-out .jsonl, .json, or .csv file.",
    )
    parser.add_argument(
        "--baseline-model",
        type=str,
        default="cross-encoder/nli-deberta-v3-small",
        help="Hugging Face ID or local path for pretrained NLI DeBERTa-v3-small.",
    )
    parser.add_argument(
        "--finetuned-model",
        type=str,
        required=True,
        help="Local path to your fine-tuned PyTorch checkpoint directory.",
    )
    parser.add_argument("--threshold", type=float, default=0.5, help="Entailment threshold for PASS.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--baseline-pass-idx", type=int, default=None)
    parser.add_argument("--finetuned-pass-idx", type=int, default=None)
    parser.add_argument(
        "--export-csv",
        type=Path,
        default=Path("heldout_eval_details.csv"),
        help="Output CSV containing per-example scores and regressions.",
    )
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    records = load_dataset(args.test_file)
    y_true = np.array([r["label"] for r in records], dtype=int)

    print(f"Loaded {len(records)} held-out examples from {args.test_file} (device={device}, FP32)")
    print(f"Class balance -> PASS (1): {int(np.sum(y_true == 1))} | BLOCK (0): {int(np.sum(y_true == 0))}\n")

    base_probs, base_meta = predict_scores(
        args.baseline_model,
        records,
        batch_size=args.batch_size,
        pass_idx_override=args.baseline_pass_idx,
        device=device,
    )
    ft_probs, ft_meta = predict_scores(
        args.finetuned_model,
        records,
        batch_size=args.batch_size,
        pass_idx_override=args.finetuned_pass_idx,
        device=device,
    )

    print(f"Baseline  id2label={base_meta['id2label']} -> using index {base_meta['pass_idx']} for PASS")
    print(f"Finetuned id2label={ft_meta['id2label']} -> using index {ft_meta['pass_idx']} for PASS\n")

    base_res = compute_metrics(y_true, base_probs, threshold=args.threshold)
    ft_res = compute_metrics(y_true, ft_probs, threshold=args.threshold)

    # 1. Overall Comparison Table
    header = (
        f"{'Model':<32} | {'Correct':<9} | {'Macro-F1':>8} | "
        f"{'BLOCK Rec':>9} | {'False PASS':>10} | {'False BLOCK':>11}"
    )
    print(header)
    print("-" * len(header))
    for name, res in [
        ("Pretrained DeBERTa-v3-small", base_res),
        ("Fine-tuned Checkpoint", ft_res),
    ]:
        corr_str = f"{res['correct']}/{res['total']}"
        print(
            f"{name:<32} | {corr_str:<9} | {res['macro_f1']:>8.4f} | "
            f"{res['block_recall']:>9.4f} | {res['false_pass']:>10d} | {res['false_block']:>11d}"
        )

    # 2. Selection Criteria & Statistical Significance Check
    base_ok = base_res["y_pred"] == y_true
    ft_ok = ft_res["y_pred"] == y_true
    regressions, improvements, p_val = exact_mcnemar_pvalue(base_ok, ft_ok)

    print("\n--- Checkpoint Selection & Significance Checks ---")
    print(f"Macro-F1 delta       : {ft_res['macro_f1'] - base_res['macro_f1']:+.4f}")
    print(
        f"BLOCK recall check   : {ft_res['block_recall']:.4f} vs {base_res['block_recall']:.4f} "
        f"({'PASS' if ft_res['block_recall'] >= base_res['block_recall'] else 'FAIL'})"
    )
    print(f"McNemar paired diff  : +{improvements} fixed, -{regressions} regressed (exact p = {p_val:.4f})")

    # 3. Slice Breakdown (e.g., paraphrase_guard vs unseen_lectures)
    slices = sorted({r["slice"] for r in records})
    if len(slices) > 1 or slices[0] != "general":
        print("\n--- Slice Breakdown ---")
        for sl in slices:
            mask = np.array([r["slice"] == sl for r in records])
            b_sl = compute_metrics(y_true[mask], base_probs[mask], threshold=args.threshold)
            f_sl = compute_metrics(y_true[mask], ft_probs[mask], threshold=args.threshold)
            sl_reg = int(np.sum((b_sl["y_pred"] == y_true[mask]) & (f_sl["y_pred"] != y_true[mask])))
            print(
                f"[{sl}] n={int(np.sum(mask))} | "
                f"Base F1={b_sl['macro_f1']:.4f} ({b_sl['correct']}/{b_sl['total']}) -> "
                f"FT F1={f_sl['macro_f1']:.4f} ({f_sl['correct']}/{f_sl['total']}) | "
                f"Regressions={sl_reg}"
            )

    # 4. Export per-example results for error analysis
    with args.export_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "id",
                "slice",
                "gold_label",
                "base_prob",
                "base_pred",
                "ft_prob",
                "ft_pred",
                "status",
                "evidence",
                "claim",
            ]
        )
        for i, r in enumerate(records):
            g = "PASS" if r["label"] == 1 else "BLOCK"
            bp = "PASS" if base_res["y_pred"][i] == 1 else "BLOCK"
            fp = "PASS" if ft_res["y_pred"][i] == 1 else "BLOCK"
            if bp != g and fp == g:
                status = "IMPROVED"
            elif bp == g and fp != g:
                status = "REGRESSED"
            elif fp != g:
                status = "BOTH_WRONG"
            else:
                status = "BOTH_RIGHT"

            writer.writerow(
                [
                    r["id"],
                    r["slice"],
                    g,
                    round(float(base_probs[i]), 4),
                    bp,
                    round(float(ft_probs[i]), 4),
                    fp,
                    status,
                    r["evidence"],
                    r["claim"],
                ]
            )

    print(f"\nSaved full per-example comparison to {args.export_csv}")


if __name__ == "__main__":
    main()