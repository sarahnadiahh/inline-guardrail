FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    TOKENIZERS_PARALLELISM=false \
    GUARDRAIL_MODEL=nli-deberta-finetuned-onnx

WORKDIR /app

# Install Python dependencies first to leverage Docker layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Package the current demo and its verified ONNX FP32 checkpoint.
COPY app.py demo_routes.py gemini_guardrail.py pdf_evidence.py web_evidence.py evidence_passages.py table_structure.py source_names.py ./
COPY static/demo/ ./static/demo/
COPY training_runs/deberta_voice_run1/optimized/deberta_fp32.onnx training_runs/deberta_voice_run1/optimized/tokenizer.json training_runs/deberta_voice_run1/optimized/tokenizer_config.json ./training_runs/deberta_voice_run1/optimized/

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
