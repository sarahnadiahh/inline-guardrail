FROM python:3.11-slim

# Prevent Python from writing .pyc files and enable unbuffered logging
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/app/hf_cache

WORKDIR /app

# Install system dependencies required for ONNX Runtime CPU optimizations
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install dependencies separately to leverage layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Bake the tokenizer assets into the image to prevent cold-start network latency
RUN python -c "from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('cross-encoder/nli-distilroberta-base')"

# Copy application code and the ONNX dynamic model
COPY app.py demo_routes.py gemini_guardrail.py pdf_evidence.py web_evidence.py ./
COPY static/demo ./static/demo
COPY guardrail_model ./guardrail_model
COPY guardrail_finetuned_phase5_int8.onnx .
COPY guardrail_phase5_int8.onnx .
COPY guardrail_nli_dynamic_int8.onnx .

EXPOSE 8000

# Run Uvicorn bound to 0.0.0.0 for container networking
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
