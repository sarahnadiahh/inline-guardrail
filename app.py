from contextlib import asynccontextmanager
from pathlib import Path
import os
import time
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from transformers import AutoTokenizer

MODEL_DIR = os.getenv("MODEL_DIR", "./guardrail_finetuned")
ONNX_PATH = os.getenv("ONNX_PATH", "./guardrail_finetuned_phase5_int8.onnx")
ORT_THREADS = int(os.getenv("ORT_THREADS", str(min(4, os.cpu_count() or 4))))
# Confirmed by the checkpoint config and optimize_deberta_checkpoint.py export.
NLI_LABEL_ORDER = ("contradiction", "entailment", "neutral")
PASS_THRESHOLD = 0.5

state: dict = {}


def guardrail_probabilities(probabilities):
    """Collapse this checkpoint's three NLI classes into supported/unsupported."""
    probabilities = np.asarray(probabilities)
    if probabilities.shape != (3,) or not np.isfinite(probabilities).all():
        raise ValueError("Expected three finite NLI probabilities in contradiction/entailment/neutral order")
    return float(probabilities[1]), float(probabilities[0] + probabilities[2])


class PredictRequest(BaseModel):
    context: str = Field(..., min_length=1)
    response: str = Field(..., min_length=1)


class PredictResponse(BaseModel):
    verdict: str
    confidence: float
    pass_probability: float
    block_probability: float
    token_count: int
    latency_ms: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)

    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    sess_options.intra_op_num_threads = ORT_THREADS

    session = ort.InferenceSession(
        ONNX_PATH,
        sess_options=sess_options,
        providers=["CPUExecutionProvider"],
    )

    input_meta = session.get_inputs()
    valid_input_names = {inp.name for inp in input_meta}
    seq_dim = input_meta[0].shape[1] if len(input_meta[0].shape) > 1 else None
    dynamic_seq = not isinstance(seq_dim, int)
    max_seq_len = 512 if dynamic_seq else int(seq_dim)

    # Pre-warm ONNX Runtime memory arenas and MLAS thread pools
    warmup_len = 16 if dynamic_seq else max_seq_len
    dummy_inputs = {
        name: np.ones((1, warmup_len), dtype=np.int64)
        for name in valid_input_names
    }
    for _ in range(3):
        outputs = session.run(None, dummy_inputs)
        if not outputs or np.asarray(outputs[0]).shape != (1, 3):
            raise RuntimeError("This API requires the three-class NLI checkpoint (contradiction, entailment, neutral).")

    state["tokenizer"] = tokenizer
    state["session"] = session
    state["valid_inputs"] = valid_input_names
    state["dynamic_seq"] = dynamic_seq
    state["max_seq_len"] = max_seq_len
    print(
        f"ONNX guardrail ready | threads={ORT_THREADS} | "
        f"padding={'dynamic' if dynamic_seq else f'fixed_{max_seq_len}'}"
    )
    yield
    state.clear()


app = FastAPI(title="Inline Guardrail ONNX API", lifespan=lifespan)


@app.get("/health")
def health():
    if "session" not in state:
        raise HTTPException(status_code=503, detail="Model session not initialized")
    return {
        "status": "ok",
        "model_loaded": True,
        "model_mode": "nli-deberta-finetuned-onnx",
        "onnx_path": ONNX_PATH,
        "intra_op_num_threads": ORT_THREADS,
        "nli_label_order": list(NLI_LABEL_ORDER),
        "pass_threshold": PASS_THRESHOLD,
        "padding_mode": "dynamic" if state["dynamic_seq"] else f"fixed_{state['max_seq_len']}",
    }


def validate_demo_pair(context, response):
    if 'tokenizer' not in state or 'session' not in state:
        raise HTTPException(503, 'Model session not initialized')
    encoded = state['tokenizer'](context, response, truncation=False, return_tensors='np')
    if encoded['input_ids'].shape[1] > state['max_seq_len']:
        raise HTTPException(400, 'Reference/answer pair exceeds the model token limit. Use a shorter passage.')


@app.post("/v1/guardrail", response_model=PredictResponse, include_in_schema=False)
@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest):
    t0 = time.perf_counter()
    tokenizer = state["tokenizer"]
    session = state["session"]

    padding_strategy = True if state["dynamic_seq"] else "max_length"
    encoded = tokenizer(
        payload.context,
        payload.response,
        padding=padding_strategy,
        truncation=False,
        max_length=state["max_seq_len"],
        return_tensors="np",
    )
    if encoded['input_ids'].shape[1] > state['max_seq_len']:
        raise HTTPException(400, 'Reference/answer pair exceeds the model token limit.')

    ort_inputs = {
        k: v.astype(np.int64)
        for k, v in encoded.items()
        if k in state["valid_inputs"]
    }
    token_count = int(ort_inputs["input_ids"].shape[1])

    logits = session.run(None, ort_inputs)[0][0]
    exp_logits = np.exp(logits - np.max(logits))
    probs = exp_logits / np.sum(exp_logits)

    pass_prob, block_prob = guardrail_probabilities(probs)
    verdict = "PASS" if pass_prob >= PASS_THRESHOLD else "BLOCK"
    confidence = pass_prob if verdict == "PASS" else block_prob
    latency_ms = (time.perf_counter() - t0) * 1000.0

    return PredictResponse(
        verdict=verdict,
        confidence=round(confidence, 4),
        pass_probability=round(pass_prob, 4),
        block_probability=round(block_prob, 4),
        token_count=token_count,
        latency_ms=round(latency_ms, 2),
    )


from demo_routes import create_demo_router

app.include_router(create_demo_router(predict, PredictRequest, validate_demo_pair))
app.mount('/demo-assets', StaticFiles(directory=Path(__file__).resolve().parent/'static'/'demo'), name='demo-assets')
