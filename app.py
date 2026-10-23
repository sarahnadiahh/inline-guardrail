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

    yield

    print("Shutting down API...")
    tokenizer = None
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

    return GuardrailResponse(
        verdict=verdict,
        confidence=round(confidence, 4),
        latency_ms=round(latency_ms, 2)
    )
