import time
import os
import numpy as np
import onnxruntime as ort
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoTokenizer

tokenizer = None
session = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global tokenizer, session
    
    print("Loading tokenizer and ONNX INT8 engine...")
    tokenizer = AutoTokenizer.from_pretrained("cross-encoder/nli-distilroberta-base")
    
    session_options = ort.SessionOptions()
    session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session_options.intra_op_num_threads = 4
    
    onnx_path = os.path.abspath("guardrail_phase5_int8.onnx")
    session = ort.InferenceSession(onnx_path, sess_options=session_options, providers=["CPUExecutionProvider"])
    
    # FIX: Warm-up pass matches the strict 512-token requirement
    dummy_inputs = {
        "input_ids": np.zeros((1, 512), dtype=np.int64),
        "attention_mask": np.zeros((1, 512), dtype=np.int64)
    }
    session.run(None, dummy_inputs)
    
    print("Guardrail API initialized and ready.")
    yield
    print("Shutting down API...")
    tokenizer = None
    session = None

app = FastAPI(title="Inline Guardrail Microservice", lifespan=lifespan)

class GuardrailRequest(BaseModel):
    context: str = Field(..., description="The verified source context.")
    response: str = Field(..., description="The generated draft to verify.")

class GuardrailResponse(BaseModel):
    verdict: str
    confidence: float
    latency_ms: float

def softmax(x):
    e_x = np.exp(x - np.max(x, axis=1, keepdims=True))
    return e_x / e_x.sum(axis=1, keepdims=True)

@app.post("/v1/guardrail", response_model=GuardrailResponse)
def verify_claim(request: GuardrailRequest):
    start_time = time.perf_counter()
    
    # FIX: Restore padding='max_length' to feed the model exactly 512 tokens
    encoding = tokenizer(
        text=request.context,
        text_pair=request.response,
        max_length=512,
        padding='max_length',
        truncation='only_first',
        return_tensors='np'
    )
    
    onnx_inputs = {
        "input_ids": encoding['input_ids'],
        "attention_mask": encoding['attention_mask']
    }
    
    logits = session.run(["logits"], onnx_inputs)[0]
    probabilities = softmax(logits).flatten()
    
    latency_ms = (time.perf_counter() - start_time) * 1000
    
    pass_prob = float(probabilities[1])
    block_prob = float(probabilities[0])
    
    verdict = "PASS" if pass_prob > block_prob else "BLOCK"
    confidence = pass_prob if verdict == "PASS" else block_prob
    
    return GuardrailResponse(
        verdict=verdict,
        confidence=round(confidence, 4),
        latency_ms=round(latency_ms, 2)
    )