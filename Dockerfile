# Contract Intelligence & Risk Scoring API (Week 4, Day 1-3)
#
# Bakes in the Python/ML dependencies and spaCy's pretrained pipeline so the
# image is runnable standalone. Two artifact sets are intentionally NOT
# copied into the image, since they're gitignored binary weights that don't
# belong in source control or a build context:
#   - models/legal_clause_classifier/  (fine-tuned by src/classification/train.py)
#   - vector_db/faiss_index.bin        (built by src/vector_search/build_faiss.py)
# Mount them as volumes (see docker-compose.yml) if you have them locally.
# Without the classifier, /predict and /upload 503 with a clear message
# instead of crashing (see src/classification/predict.py); without the FAISS
# index, /search does the same (see src/api/routes.py).
FROM python:3.11-slim

# poppler-utils -> pdf2image (rasterizing scanned PDF pages)
# tesseract-ocr -> pytesseract (OCR of scanned pages)
RUN apt-get update && apt-get install -y --no-install-recommends \
        tesseract-ocr \
        poppler-utils \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && python -m spacy download en_core_web_sm

COPY src/ src/
COPY frontend/ frontend/
COPY data/raw/CUAD_v1.json data/raw/CUAD_v1.json
COPY vector_db/cuad_embeddings.npy vector_db/cuad_embeddings.npy
COPY vector_db/cuad_metadata.pkl vector_db/cuad_metadata.pkl

RUN useradd --create-home appuser \
    && mkdir -p /app/logs /app/models /app/uploads /app/results \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
