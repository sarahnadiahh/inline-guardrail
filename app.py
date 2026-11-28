import os
import time
from pathlib import Path
import numpy as np
import onnxruntime as ort
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from transformers import AutoTokenizer


ROOT = Path(__file__).resolve().parent
# Keep the original model available for reproducible comparisons.
MODEL_MODE = os.environ.get("GUARDRAIL_MODEL", "nli-fast").lower()
MODEL_FILES = {
    "binary": "guardrail_finetuned_phase5_int8.onnx",
    "nli": "guardrail_phase5_int8.onnx",
    "nli-fast": "guardrail_nli_dynamic_int8.onnx",
    "nli-finetuned": None,
    "nli-finetuned-int8": "training_runs/anli_r1_4500_run2/onnx_export/candidate_int8.onnx",
    "nli-wanli-int8": "training_runs/wanli_pilot_run1/onnx_export/candidate_int8.onnx",
    "nli-deberta": None,
    "nli-deberta-finetuned": None,
    "nli-deberta-finetuned-onnx": "training_runs/deberta_voice_run1/optimized/deberta_fp32.onnx",
}
if MODEL_MODE not in MODEL_FILES:
    raise RuntimeError('GUARDRAIL_MODEL must be one of: ' + ', '.join(MODEL_FILES))
MODEL_PATH = str(ROOT / (os.getenv('GUARDRAIL_CHECKPOINT') or 'training_runs/anli_r1_run3/model')) if MODEL_MODE == 'nli-finetuned' else str(ROOT / 'guardrail_model')
ONNX_PATH = str(ROOT / MODEL_FILES[MODEL_MODE]) if MODEL_FILES[MODEL_MODE] else None
if MODEL_MODE == 'nli-finetuned-int8':
    MODEL_PATH = str(ROOT / 'training_runs/anli_r1_4500_run2/onnx_export')
elif MODEL_MODE == 'nli-wanli-int8':
    MODEL_PATH = str(ROOT / 'training_runs/wanli_pilot_run1/onnx_export')
elif MODEL_MODE == 'nli-deberta':
    MODEL_PATH = 'cross-encoder/nli-deberta-v3-small'
elif MODEL_MODE == 'nli-deberta-finetuned':
    MODEL_PATH = str(ROOT / 'training_runs/deberta_voice_run1/model')
elif MODEL_MODE == 'nli-deberta-finetuned-onnx':
    MODEL_PATH = str(ROOT / 'training_runs/deberta_voice_run1/optimized')
PYTORCH_MODES = ('nli-finetuned', 'nli-deberta', 'nli-deberta-finetuned')
PASS_THRESHOLD = {'nli-finetuned-int8': .55, 'nli-wanli-int8': .60}.get(MODEL_MODE, .5)
EXPECTED_CLASSES = 3 if MODEL_MODE.startswith("nli") else 2
MAX_LENGTH = 512
ORT_THREADS = 2

tokenizer = None
session = None
input_padding = "max_length"
pytorch_model = None
torch = None
label_order = [0, 1, 2]


def nli_label_order(id2label):
    labels = {str(label).lower(): int(index) for index, label in id2label.items()}
    if set(labels) != {'contradiction', 'entailment', 'neutral'} or sorted(labels.values()) != [0, 1, 2]:
        raise RuntimeError('Fine-tuned checkpoint must have explicit contradiction/entailment/neutral labels.')
    return [labels[label] for label in ('contradiction', 'entailment', 'neutral')]


def model_is_ready():
    return tokenizer is not None and (pytorch_model is not None if MODEL_MODE in PYTORCH_MODES else session is not None)


def run_inference(context, response):
    encoding = tokenizer(text=context, text_pair=response, max_length=MAX_LENGTH,
                         padding=input_padding, truncation='only_first',
                         return_tensors='pt' if MODEL_MODE in PYTORCH_MODES else 'np')
    if MODEL_MODE in PYTORCH_MODES:
        with torch.inference_mode():
            return pytorch_model(**encoding).logits.detach().cpu().numpy()[:, label_order]
    return session.run(None, {'input_ids': encoding['input_ids'], 'attention_mask': encoding['attention_mask']})[0]


@asynccontextmanager
async def lifespan(app: FastAPI):
    global tokenizer, session, input_padding, pytorch_model, torch, label_order

    if MODEL_MODE != 'nli-deberta' and not os.path.isdir(MODEL_PATH):
        raise RuntimeError(
            f"Fine-tuned model directory not found: {MODEL_PATH}."
        )

    if ONNX_PATH is not None and not os.path.isfile(ONNX_PATH):
        raise RuntimeError(
            f"ONNX model not found: {ONNX_PATH}."
        )

    print("Loading local tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH,
        local_files_only=True
    )

    if MODEL_MODE in PYTORCH_MODES:
        try:
            import torch as torch_module
            from transformers import AutoModelForSequenceClassification
        except ImportError as error:
            raise RuntimeError('This mode requires PyTorch. Install requirements-training.txt in this environment.') from error
        torch = torch_module
        torch.set_num_threads(ORT_THREADS)
        print(f'Loading experimental PyTorch FP32 checkpoint: {MODEL_PATH}')
        pytorch_model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH, local_files_only=True).to('cpu').eval()
        label_order = nli_label_order(pytorch_model.config.id2label)
        if pytorch_model.config.num_labels != 3:
            raise RuntimeError('Expected a three-class NLI checkpoint.')
        input_padding = False
    else:
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.intra_op_num_threads = ORT_THREADS
        precision = 'FP32' if MODEL_MODE == 'nli-deberta-finetuned-onnx' else 'INT8'
        print(f'Loading {MODEL_MODE} ONNX {precision} model...')
        session = ort.InferenceSession(ONNX_PATH, sess_options=options, providers=['CPUExecutionProvider'])
        input_names = {item.name for item in session.get_inputs()}
        sequence_dimension = session.get_inputs()[0].shape[1]
        input_padding = 'max_length' if isinstance(sequence_dimension, int) else False
        if not {'input_ids', 'attention_mask'}.issubset(input_names):
            raise RuntimeError(f'Unexpected ONNX inputs: {sorted(input_names)}')
        if not session.get_outputs():
            raise RuntimeError('The ONNX model has no outputs.')
    warmup_logits = run_inference('The source says the meeting starts at 10 AM.', 'The meeting starts at 10 AM.')

    if warmup_logits.shape != (1, EXPECTED_CLASSES):
        raise RuntimeError(
            f"Expected {EXPECTED_CLASSES} output classes, got logits shape "
            f"{warmup_logits.shape}."
        )

    print(f"Guardrail API is ready (model_mode={MODEL_MODE}).")

    try:
        yield
    finally:
        print('Shutting down API...')
        tokenizer = None
        session = None
        pytorch_model = None
        torch = None


app = FastAPI(
    title="Inline Guardrail Microservice",
    description=(
        "Source-grounded PASS/BLOCK inference using binary or NLI "
        "classification with ONNX FP32/INT8 or a PyTorch checkpoint."
    ),
    version="1.1.0",
    lifespan=lifespan,
)


class GuardrailRequest(BaseModel):
    context: str = Field(
        ...,
        min_length=1,
        description="Verified source context.",
    )
    response: str = Field(
        ...,
        min_length=1,
        description="Generated response to verify.",
    )


class GuardrailResponse(BaseModel):
    verdict: str
    confidence: float
    pass_probability: float
    block_probability: float
    latency_ms: float
    model_mode: str


def softmax(logits):
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_logits = np.exp(shifted)
    return exp_logits / np.sum(exp_logits, axis=1, keepdims=True)


@app.get("/health")
def health_check():
    return {
        "status": (
            "healthy"
            if model_is_ready()
            else "starting"
        ),
        "model_loaded": model_is_ready(),
        "model_mode": MODEL_MODE,
        "pass_threshold": PASS_THRESHOLD,
        "backend": 'pytorch-fp32' if MODEL_MODE in PYTORCH_MODES else ('onnx-fp32' if MODEL_MODE == 'nli-deberta-finetuned-onnx' else 'onnx-int8'),
        "project_finetuned": MODEL_MODE in ('binary', 'nli-finetuned', 'nli-finetuned-int8', 'nli-wanli-int8', 'nli-deberta-finetuned', 'nli-deberta-finetuned-onnx'),
    }


@app.post("/v1/guardrail", response_model=GuardrailResponse)
def verify_claim(request: GuardrailRequest):
    if not model_is_ready():
        raise HTTPException(
            status_code=503,
            detail="Guardrail model is not ready.",
        )

    if not request.context.strip() or not request.response.strip():
        raise HTTPException(
            status_code=400,
            detail=(
                "Context and response fields cannot be "
                "empty or whitespace-only."
            ),
        )

    start_time = time.perf_counter()

    try:
        logits = run_inference(request.context, request.response)

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Inference failed: {exc}",
        ) from exc

    if logits.shape != (1, EXPECTED_CLASSES):
        raise HTTPException(
            status_code=500,
            detail=f"Expected logits shape (1, {EXPECTED_CLASSES}), got {logits.shape}.",
        )

    probabilities = softmax(logits)[0]

    pass_probability, block_probability = guardrail_probabilities(probabilities, MODEL_MODE)
    predicted_label = int(pass_probability < PASS_THRESHOLD)

    verdict = "PASS" if predicted_label == 0 else "BLOCK"

    confidence = (
        pass_probability
        if predicted_label == 0
        else block_probability
    )

    latency_ms = (time.perf_counter() - start_time) * 1000

    return GuardrailResponse(
        verdict=verdict,
        confidence=round(confidence, 4),
        pass_probability=round(pass_probability, 4),
        block_probability=round(block_probability, 4),
        latency_ms=round(latency_ms, 2),
        model_mode=MODEL_MODE,
    )


def guardrail_probabilities(probabilities, mode):
    """Collapse NLI contradiction AND neutral into BLOCK, never discard neutral."""
    if mode in ("nli", "nli-fast", "nli-finetuned", "nli-finetuned-int8", "nli-wanli-int8", "nli-deberta", "nli-deberta-finetuned", "nli-deberta-finetuned-onnx"):
        # Canonical NLI order; checkpoint logits are reordered from its config.
        return float(probabilities[1]), float(probabilities[0] + probabilities[2])
    return float(probabilities[0]), float(probabilities[1])


def validate_demo_pair(context, response):
    if not model_is_ready():
        raise HTTPException(503, "The guardrail is not ready yet.")
    encoded = tokenizer(context, response, truncation=False)
    if len(encoded["input_ids"]) > MAX_LENGTH:
        raise HTTPException(400, "This demo supports 512 tokens per reference/answer pair. Shorten the text and try again.")


from demo_routes import create_demo_router

app.include_router(create_demo_router(verify_claim, GuardrailRequest, validate_demo_pair))
app.mount("/demo-assets", StaticFiles(directory=ROOT / "static" / "demo"), name="demo-assets")
