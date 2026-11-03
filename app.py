<<<<<<< HEAD
import time
import torch
import torch.nn.functional as F
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from transformers import AutoTokenizer, AutoModelForSequenceClassification

tokenizer = None
model = None
device = torch.device('cpu')

@asynccontextmanager
async def lifespan(app: FastAPI):
    global tokenizer, model

    print("Loading baseline zero-shot model for robust demo...")
    # Using the robust baseline model instead of the overfit fine-tuned weights
    model_name = "cross-encoder/nli-distilroberta-base"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    base_model = AutoModelForSequenceClassification.from_pretrained(model_name)

    # Quantize dynamically for speed
    model = torch.quantization.quantize_dynamic(
        base_model,
        {torch.nn.Linear},
        dtype=torch.qint8
    )
    model.to(device)
    model.eval()
    print("Guardrail API initialized and ready for requests.")

=======
import os
import time
import numpy as np
import onnxruntime as ort
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoTokenizer

MODEL_PATH = "./guardrail_finetuned"
ONNX_PATH = os.path.abspath("guardrail_finetuned_phase5_int8.onnx")
MAX_LENGTH = 512
ORT_THREADS = 2

tokenizer = None
session = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global tokenizer, session

    if not os.path.isdir(MODEL_PATH):
        raise RuntimeError(
            f"Fine-tuned model directory not found: {MODEL_PATH}. "
            "Run Phase 2 first."
        )
    if not os.path.isfile(ONNX_PATH):
        raise RuntimeError(
            f"Quantized ONNX model not found: {ONNX_PATH}. "
            "Run Phase 5 Step 4 first."
        )

    print("Loading fine-tuned tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH, local_files_only=True
    )

    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.intra_op_num_threads = ORT_THREADS

    print("Loading fine-tuned ONNX INT8 model...")
    session = ort.InferenceSession(
        ONNX_PATH,
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )

    input_names = {item.name for item in session.get_inputs()}
    expected_inputs = {"input_ids", "attention_mask"}
    if not expected_inputs.issubset(input_names):
        raise RuntimeError(
            f"Unexpected ONNX inputs: {sorted(input_names)}"
        )

    output_names = [item.name for item in session.get_outputs()]
    if not output_names:
        raise RuntimeError("The ONNX model has no outputs.")

    # Verify the two-class output shape with a real tokenized example.
    warmup = tokenizer(
        text="The source says the meeting starts at 10 AM.",
        text_pair="The meeting starts at 10 AM.",
        max_length=MAX_LENGTH,
        padding="max_length",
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

    if warmup_logits.ndim != 2 or warmup_logits.shape[1] != 2:
        raise RuntimeError(
            f"Expected two output classes, got logits shape {warmup_logits.shape}. "
            "Check that Phase 5 exported guardrail_finetuned."
        )

    print("Fine-tuned ONNX guardrail API is ready.")
>>>>>>> 57d34f5 (Add Dockerized ONNX guardrail implementation)
    yield

    print("Shutting down API...")
    tokenizer = None
<<<<<<< HEAD
    model = None

app = FastAPI(
    title="Inline Guardrail Microservice",
    description="Real-time sub-second hallucination detection API for LLMs",
    version="1.0.0",
    lifespan=lifespan
)

app.mount("/static", StaticFiles(directory="static"), name="static")

class GuardrailRequest(BaseModel):
    context: str = Field(..., description="The verified source context or reference text.")
    response: str = Field(..., description="The LLM-generated draft response to verify.")

class GuardrailResponse(BaseModel):
    verdict: str = Field(..., description="'PASS' (Factual) or 'BLOCK' (Hallucinated)")
    confidence: float = Field(..., description="Softmax confidence score for the verdict (0.0 to 1.0)")
    latency_ms: float = Field(..., description="Total inference time spent processing the request in ms")

@app.get("/health")
def health_check():
    return {"status": "healthy", "model_loaded": model is not None}

@app.get("/")
def home():
    return FileResponse("static/index.html")

@app.post("/v1/guardrail", response_model=GuardrailResponse)
def verify_claim(request: GuardrailRequest):
    if not request.context.strip() or not request.response.strip():
        raise HTTPException(status_code=400, detail="Context and response fields cannot be empty.")

    start_time = time.perf_counter()

    encoding = tokenizer(
        text=request.context,
        text_pair=request.response,
        max_length=512,
        padding='max_length',
        truncation='only_first',
        return_tensors='pt'
    )

    input_ids = encoding['input_ids'].to(device)
    attention_mask = encoding['attention_mask'].to(device)

    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits
        probabilities = F.softmax(logits, dim=1).flatten()

    end_time = time.perf_counter()
    latency_ms = (end_time - start_time) * 1000

    # Baseline model classes: [0: Contradiction/BLOCK, 1: Entailment/PASS, 2: Neutral]
    # We map Entailment (1) to PASS, and Contradiction (0) to BLOCK
    pass_prob = probabilities[1].item()
    block_prob = probabilities[0].item()

    verdict = "PASS" if pass_prob > block_prob else "BLOCK"
    confidence = pass_prob if verdict == "PASS" else block_prob
=======
    session = None


app = FastAPI(
    title="Inline Guardrail Microservice",
    description="Binary guardrail inference using the fine-tuned model and ONNX Runtime INT8.",
    version="1.1.0",
    lifespan=lifespan,
)


class GuardrailRequest(BaseModel):
    context: str = Field(..., min_length=1, description="Verified source context.")
    response: str = Field(..., min_length=1, description="Generated response to verify.")


class GuardrailResponse(BaseModel):
    verdict: str
    confidence: float
    pass_probability: float
    block_probability: float
    latency_ms: float


def softmax(logits):
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_logits = np.exp(shifted)
    return exp_logits / np.sum(exp_logits, axis=1, keepdims=True)


@app.get("/health")
def health_check():
    return {
        "status": "healthy" if session is not None and tokenizer is not None else "starting",
        "model_loaded": session is not None and tokenizer is not None,
    }


@app.post("/v1/guardrail", response_model=GuardrailResponse)
def verify_claim(request: GuardrailRequest):
    if tokenizer is None or session is None:
        raise HTTPException(status_code=503, detail="Guardrail model is not ready.")

    if not request.context.strip() or not request.response.strip():
        raise HTTPException(
            status_code=400,
            detail="Context and response fields cannot be empty or whitespace-only.",
        )

    start_time = time.perf_counter()

    try:
        encoding = tokenizer(
            text=request.context,
            text_pair=request.response,
            max_length=MAX_LENGTH,
            padding="max_length",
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
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc

    if logits.ndim != 2 or logits.shape != (1, 2):
        raise HTTPException(
            status_code=500,
            detail=f"Expected logits shape (1, 2), got {logits.shape}.",
        )

    probabilities = softmax(logits)[0]

    # Phase 2 dataset mapping: label 0 = PASS, label 1 = BLOCK.
    pass_probability = float(probabilities[0])
    block_probability = float(probabilities[1])
    predicted_label = int(np.argmax(probabilities))
    verdict = "PASS" if predicted_label == 0 else "BLOCK"
    confidence = pass_probability if predicted_label == 0 else block_probability

    latency_ms = (time.perf_counter() - start_time) * 1000
>>>>>>> 57d34f5 (Add Dockerized ONNX guardrail implementation)

    return GuardrailResponse(
        verdict=verdict,
        confidence=round(confidence, 4),
<<<<<<< HEAD
        latency_ms=round(latency_ms, 2)
=======
        pass_probability=round(pass_probability, 4),
        block_probability=round(block_probability, 4),
        latency_ms=round(latency_ms, 2),
>>>>>>> 57d34f5 (Add Dockerized ONNX guardrail implementation)
    )
