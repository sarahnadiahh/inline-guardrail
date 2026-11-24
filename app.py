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
MODEL_PATH = str(ROOT / "guardrail_model")
# Keep the original model available for reproducible comparisons.
MODEL_MODE = os.environ.get("GUARDRAIL_MODEL", "binary").lower()
MODEL_FILES = {
    "binary": "guardrail_finetuned_phase5_int8.onnx",
    "nli": "guardrail_phase5_int8.onnx",
    "nli-fast": "guardrail_nli_dynamic_int8.onnx",
}
if MODEL_MODE not in MODEL_FILES:
    raise RuntimeError("GUARDRAIL_MODEL must be 'binary', 'nli', or 'nli-fast'.")
ONNX_PATH = str(ROOT / MODEL_FILES[MODEL_MODE])
EXPECTED_CLASSES = 3 if MODEL_MODE.startswith("nli") else 2
MAX_LENGTH = 512
ORT_THREADS = 2

tokenizer = None
session = None
input_padding = "max_length"


@asynccontextmanager
async def lifespan(app: FastAPI):
    global tokenizer, session, input_padding

    if not os.path.isdir(MODEL_PATH):
        raise RuntimeError(
            f"Fine-tuned model directory not found: {MODEL_PATH}."
        )

    if not os.path.isfile(ONNX_PATH):
        raise RuntimeError(
            f"Quantized ONNX model not found: {ONNX_PATH}."
        )

    print("Loading local tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH,
        local_files_only=True
    )

    options = ort.SessionOptions()
    options.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )
    options.intra_op_num_threads = ORT_THREADS

    print(f"Loading {MODEL_MODE} ONNX INT8 model...")
    session = ort.InferenceSession(
        ONNX_PATH,
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )

    input_names = {item.name for item in session.get_inputs()}
    sequence_dimension = session.get_inputs()[0].shape[1]
    input_padding = "max_length" if isinstance(sequence_dimension, int) else False
    expected_inputs = {"input_ids", "attention_mask"}

    if not expected_inputs.issubset(input_names):
        raise RuntimeError(
            f"Unexpected ONNX inputs: {sorted(input_names)}"
        )

    output_names = [item.name for item in session.get_outputs()]

    if not output_names:
        raise RuntimeError("The ONNX model has no outputs.")

    # Warm-up inference
    warmup = tokenizer(
        text="The source says the meeting starts at 10 AM.",
        text_pair="The meeting starts at 10 AM.",
        max_length=MAX_LENGTH,
        padding=input_padding,
        truncation="only_first",
        return_tensors="np",
    )

    warmup_logits = session.run(
        None,
        {
            "input_ids": warmup["input_ids"],
            "attention_mask": warmup["attention_mask"],
        },
    )[0]

    if warmup_logits.shape != (1, EXPECTED_CLASSES):
        raise RuntimeError(
            f"Expected {EXPECTED_CLASSES} output classes, got logits shape "
            f"{warmup_logits.shape}."
        )

    print(f"Guardrail API is ready (model_mode={MODEL_MODE}).")

    yield

    print("Shutting down API...")
    tokenizer = None
    session = None


app = FastAPI(
    title="Inline Guardrail Microservice",
    description=(
        "Source-grounded PASS/BLOCK inference using binary or NLI "
        "classification and ONNX Runtime INT8."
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
            if session is not None and tokenizer is not None
            else "starting"
        ),
        "model_loaded": session is not None and tokenizer is not None,
        "model_mode": MODEL_MODE,
    }


@app.post("/v1/guardrail", response_model=GuardrailResponse)
def verify_claim(request: GuardrailRequest):
    if tokenizer is None or session is None:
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
        encoding = tokenizer(
            text=request.context,
            text_pair=request.response,
            max_length=MAX_LENGTH,
            padding=input_padding,
            truncation="only_first",
            return_tensors="np",
        )

        logits = session.run(
            None,
            {
                "input_ids": encoding["input_ids"],
                "attention_mask": encoding["attention_mask"],
            },
        )[0]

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
    predicted_label = int(block_probability > pass_probability)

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
    if mode in ("nli", "nli-fast"):
        # Original cross-encoder/nli-distilroberta-base label order.
        return float(probabilities[1]), float(probabilities[0] + probabilities[2])
    return float(probabilities[0]), float(probabilities[1])


def validate_demo_pair(context, response):
    if tokenizer is None or session is None:
        raise HTTPException(503, "The guardrail is not ready yet.")
    encoded = tokenizer(context, response, truncation=False)
    if len(encoded["input_ids"]) > MAX_LENGTH:
        raise HTTPException(400, "This demo supports 512 tokens per reference/answer pair. Shorten the text and try again.")


from demo_routes import create_demo_router

app.include_router(create_demo_router(verify_claim, GuardrailRequest, validate_demo_pair))
app.mount("/demo-assets", StaticFiles(directory=ROOT / "static" / "demo"), name="demo-assets")
