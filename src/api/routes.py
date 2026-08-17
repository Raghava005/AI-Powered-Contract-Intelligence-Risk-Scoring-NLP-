import pickle
import shutil
import threading
from pathlib import Path

import numpy as np
from fastapi import APIRouter, File, HTTPException, UploadFile

from src.api.schemas import PredictionRequest, SearchRequest
from src.classification.predict import ClassifierNotAvailableError, predict_clause
from src.common.config import API_SUPPORTED_UPLOAD_SUFFIXES, PROJECT_ROOT
from src.ocr.extract_text import OcrDependencyError, extract_document
from src.vector_search.config import FAISS_INDEX_PATH, METADATA_PATH
from src.vector_search.embedder import ContractEmbedder

router = APIRouter()

UPLOAD_DIR = PROJECT_ROOT / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------
# Vector search artifacts - lazy-loaded singletons
# ---------------------------------------------------
# Loaded on first use (not at import time) so importing this module - e.g.
# from tests, or before build_faiss.py has been run - doesn't crash the
# whole process just to serve /health.
#
# FastAPI runs sync `def` routes (like semantic_search below) in a thread
# pool, so concurrent first requests can race here. A plain
# "if _index is None: load everything" check is NOT safe: one thread can
# see _index already set (by another thread mid-load) while _embedder is
# still None, and crash with AttributeError. Guard the whole
# check-then-load with a lock.

_index = None
_metadata = None
_embedder = None
_vector_search_lock = threading.Lock()


class VectorSearchNotAvailableError(RuntimeError):
    """Raised when the FAISS index/metadata haven't been built yet."""


def _get_vector_search():
    global _index, _metadata, _embedder

    if _index is not None:
        return _index, _metadata, _embedder

    with _vector_search_lock:
        if _index is None:
            if not FAISS_INDEX_PATH.exists() or not METADATA_PATH.exists():
                raise VectorSearchNotAvailableError(
                    f"{FAISS_INDEX_PATH} or {METADATA_PATH} not found. Run "
                    "`python -m src.vector_search.build_embeddings` then "
                    "`python -m src.vector_search.build_faiss` first."
                )

            import faiss

            index = faiss.read_index(str(FAISS_INDEX_PATH))
            with open(METADATA_PATH, "rb") as f:
                metadata = pickle.load(f)
            embedder = ContractEmbedder()

            # Assign only after everything has loaded successfully, so a
            # concurrent reader never observes a partially-initialized state.
            _index, _metadata, _embedder = index, metadata, embedder

    return _index, _metadata, _embedder


# ---------------------------------------------------
# Health
# ---------------------------------------------------


@router.get("/health")
def health():
    return {"status": "healthy", "service": "Contract Intelligence API"}


@router.get("/version")
def version():
    return {"version": "1.0.0"}


@router.get("/info")
def info():
    return {
        "project": "AI-Powered Contract Intelligence",
        "version": "1.1.0",
        "embedding_model": "all-MiniLM-L6-v2",
        "classifier": "distilroberta-base (fine-tuned on CUAD clause categories)",
        "vector_database": "FAISS",
    }


# ---------------------------------------------------
# Upload + Metadata Extraction
# ---------------------------------------------------


@router.post("/upload")
async def upload_contract(file: UploadFile = File(...)):
    extension = Path(file.filename or "").suffix.lower()

    if extension not in API_SUPPORTED_UPLOAD_SUFFIXES | {".txt"}:
        raise HTTPException(
            status_code=400, detail="Only PDF, DOCX and TXT files are allowed."
        )

    destination = UPLOAD_DIR / file.filename

    with destination.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        if extension == ".txt":
            text = destination.read_text(encoding="utf-8", errors="ignore")
        else:
            text = extract_document(destination)

        text = text.strip()
        if not text:
            raise HTTPException(status_code=422, detail="No extractable text found in document.")

        contract_length = len(text)
        sample_text = text[:512]

        label, confidence = predict_clause(sample_text)

        return {
            "filename": file.filename,
            "status": "processed",
            "location": str(destination),
            "contract_length": contract_length,
            "predicted_clause": label,
            "confidence": round(confidence, 4),
        }

    except OcrDependencyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ClassifierNotAvailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


# ---------------------------------------------------
# Clause Prediction
# ---------------------------------------------------


@router.post("/predict")
def predict(request: PredictionRequest):
    try:
        label, confidence = predict_clause(request.text)
    except ClassifierNotAvailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return {"label": label, "confidence": round(confidence, 4)}


# ---------------------------------------------------
# Semantic Search
# ---------------------------------------------------


@router.post("/search")
def semantic_search(request: SearchRequest):
    try:
        index, metadata, embedder = _get_vector_search()
    except VectorSearchNotAvailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    embedding = np.array([embedder.generate_embedding(request.query)], dtype="float32")
    distances, indices = index.search(embedding, 5)

    results = [
        {
            "label": metadata[idx]["label"],
            "similarity": round(float(1 / (1 + distance)), 4),
            "text": metadata[idx]["text"],
        }
        for distance, idx in zip(distances[0], indices[0])
    ]

    return {"query": request.query, "results": results}
