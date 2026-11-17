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

    return GuardrailResponse(
        verdict=verdict,
        confidence=round(confidence, 4),
        latency_ms=round(latency_ms, 2)
    )
