# AI-Powered Contract Intelligence & Risk Scoring (NLP)

An NLP platform for legal/compliance teams that ingests contracts (PDF/Word), extracts key
entities (dates, parties, jurisdictions), identifies clauses (termination, confidentiality,
auto-renewal, etc.), and flags anomalous or high-risk language.

Built on the [CUAD (Contract Understanding Atticus Dataset)](https://www.atticusprojectai.org/cuad),
500+ commercial contracts annotated across 41 legal clause categories.

## Tech stack

- **NLP/ML**: Hugging Face Transformers (DistilRoBERTa), spaCy, PyTorch, scikit-learn
- **Retrieval**: Sentence-Transformers + FAISS (semantic clause search)
- **Backend**: FastAPI, Uvicorn *(Celery is not used - `/upload` processes synchronously; see [Week 4 progress](#week-4-progress))*
- **Deployment**: Docker, docker-compose

## Project structure

```
src/
  common/         shared config, constants (CUAD category list, paths)
  data/           CUAD download, preprocessing, tokenization  (Week 1, Day 1-2)
  ocr/            PDF/DOCX ingestion -> raw text                (Week 1, Day 3-5)
  ner/            baseline spaCy NER training/eval              (Week 1, Day 6-7)
  classification/ fine-tuned transformer clause classifier      (Week 2)
  vector_search/  clause embeddings + FAISS semantic search      (Week 3, Day 1-3)
  api/            FastAPI app: upload/predict/search endpoints   (Week 3, Day 4-7)
scripts/        environment setup + load testing scripts
tests/          pytest unit/integration tests (run against small fixtures, no network needed)
data/
  raw/          CUAD_v1.json (committed) + source PDFs (gitignored)
  processed/    flattened/tokenized training data (gitignored)
  sample/       tiny committed fixtures used by tests
models/         trained model artifacts (gitignored - binary weights)
vector_db/      clause embeddings (committed, .npy/.pkl) + FAISS index (gitignored, *.bin)
results/        evaluation metrics written by src/classification/evaluate.py
```

## Setup

```powershell
# from the project root
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

Tesseract OCR binary (needed for Day 3-5) is a separate system install, not a pip package:
https://github.com/UB-Mannheim/tesseract/wiki (Windows installer). After installing, either
add it to PATH or set `TESSERACT_CMD` in a `.env` file to the `tesseract.exe` path.

## Week 1 progress

- [x] **Day 1-2** — Environment setup; download CUAD and preprocess into flattened
      JSONL records + tokenized (RoBERTa) training format.
      See `src/data/download_cuad.py`, `src/data/preprocess.py`, `src/data/tokenize_dataset.py`.
- [x] **Day 3-5** — OCR ingestion pipeline for raw PDFs (digital-text extraction with OCR
      fallback via Tesseract) plus DOCX support.
      See `src/ocr/`.
- [x] **Day 6-7** — Baseline spaCy NER model to extract organizations, dates, and monetary
      values from contract text.
      See `src/ner/`.

## Running Day 1-2

```powershell
# 1. Download CUAD_v1.json (SQuAD-style QA export) into data/raw/
python -m src.data.download_cuad

# 2. Flatten into per-clause JSONL records
python -m src.data.preprocess

# 3. Tokenize for transformer fine-tuning (Week 2)
python -m src.data.tokenize_dataset

# Run tests (uses data/sample/, no network required)
pytest tests/ -v
```

## Running Day 3-5

```powershell
# Drop source PDFs/DOCXs into data/raw/documents/, then:
python -m src.ocr.ingest

# Extracted text lands in data/processed/ocr_text/, with a per-document
# manifest (status, char count, digital vs. OCR method) at
# data/processed/ocr_manifest.jsonl
```

## Running Day 6-7

```powershell
# 1. Build weakly-labeled training data from CUAD's Parties/Date clause
#    annotations (Parties -> ORG, Agreement/Effective/Expiration Date -> DATE)
python -m src.ner.build_training_data

# 2. Train a baseline NER model (blank English pipeline + "ner" pipe,
#    5 epochs - CUAD contracts are long, un-truncated documents, so a single
#    epoch takes several minutes on a laptop CPU)
python -m src.ner.train_baseline_ner

# 3. Evaluate against the training data (no held-out split yet - this is a
#    train-fit sanity check, not a generalization measure; on the full CUAD
#    corpus this baseline scores P=0.48 R=0.40 F1=0.44 overall, ORG F1=0.43,
#    DATE F1=0.46). A real held-out dev split is Week 2 scope alongside the
#    transformer fine-tuning.
python -m src.ner.evaluate

# 4. Extract entities (ORG/DATE from the trained model, MONEY via regex)
python -m src.ner.baseline_extract "Total fees shall not exceed $2,500,000."
```
## Week 2 progress

- [x] **Day 1-4** — Fine-tuned `distilroberta-base` to classify CUAD's 41 legal clause
      categories. Trains on a fixed 1000-sample subset (800/100/100 train/val/test split) -
      fine-tuning end-to-end on CUAD's full ~13,800 clause spans is impractical on a laptop
      CPU, so this is a reproducible baseline rather than a maximized-accuracy model.
      See `src/classification/train.py`, `config.py`, `dataset.py`.
- [x] **Day 5-7** — Held-out test-set evaluation and an interactive CLI predictor.
      See `src/classification/evaluate.py`, `predict.py`.

**Measured results** (held-out 100-sample test split, not seen during training):

| Metric | Score |
|-----------|------:|
| Accuracy | 55.0% |
| Precision (weighted) | 39.4% |
| Recall (weighted) | 55.0% |
| F1 (weighted) | 43.9% |

See `results/evaluation_results.json` for the raw numbers from the last `evaluate.py` run.
Precision trails recall because several of the 41 categories have only 1-6 examples in the
100-sample test split - the model does reasonably on high-frequency categories (Document Name,
License Grant, Governing Law) and struggles on rare ones. Training on the full dataset with a
GPU is the natural next step to close this gap; see [Known limitations](#known-limitations).

## Running Week 2

```powershell
# 1. Fine-tune distilroberta-base on the CUAD clause-classification subset
#    (~8 min on a 16-core CPU; no GPU required)
python -m src.classification.train

# 2. Evaluate the saved model on the held-out test split
python -m src.classification.evaluate

# 3. Interactive clause classification
python -m src.classification.predict
```

## Week 3 progress

- [x] **Day 1-3** — Generated Sentence-Transformer (`all-MiniLM-L6-v2`) embeddings for all
      13,823 CUAD clause spans and indexed them in a FAISS flat-L2 index for semantic search.
      See `src/vector_search/`.
- [x] **Day 4-7** — FastAPI backend exposing upload, clause prediction, and semantic search
      as REST endpoints, plus health/version/info endpoints and automatic Swagger docs.
      See `src/api/`.

## Running Week 3

```powershell
# 1. Generate embeddings for every CUAD clause (already committed under vector_db/ -
#    only needed if you want to regenerate them)
python -m src.vector_search.build_embeddings

# 2. Build the FAISS index (gitignored *.bin - run this once after cloning)
python -m src.vector_search.build_faiss

# 3. Interactive semantic search over the CLI
python -m src.vector_search.search

# 4. Start the API (see "Running Week 4" below for the full endpoint list + Docker)
uvicorn src.api.main:app --reload
```

Example semantic search (via `POST /search` or `python -m src.vector_search.search`):
query *"automatic renewal of the contract"* surfaces **Renewal Term** and **Notice Period To
Terminate Renewal** clauses as the top matches, ranked by embedding similarity - not keyword
overlap.

## Week 4 progress

- [x] **Day 1-3** — Containerized the API and ML pipeline: `Dockerfile` (Tesseract/poppler +
      the full ML stack) and `docker-compose.yml`, which volume-mounts `models/`,
      `vector_db/`, `logs/`, and `uploads/` so gitignored binary artifacts (the fine-tuned
      classifier, the FAISS index) don't need to be baked into the image.
- [x] **Day 4-5** — Lightweight static frontend (`frontend/`, no build step) served at `/ui`
      with tabs for upload, clause classification, and semantic search; Swagger UI is free at
      `/docs`.
- [x] **Day 6-7** — Request logging (`src/api/logging_config.py`), a Locust load-testing
      script (`scripts/load_test.py`), and this documentation pass. Load testing surfaced and
      fixed a real concurrency bug (see below).

## Running Week 4

### Option A: Docker (recommended - no local Tesseract/poppler/Python install needed)

```powershell
docker compose up --build

# http://localhost:8000/docs   - Swagger UI
# http://localhost:8000/ui     - upload / classify / search frontend
# http://localhost:8000/health - health check
```

`docker compose` mounts `./models` and `./vector_db` read-only, so a locally-trained
classifier and FAISS index (see "Running Week 2/3" above) are picked up automatically without
rebuilding the image.

> Docker build/run was written and reviewed against the Dockerfile/compose spec but not
> executed end-to-end in the environment this was developed in (no Docker daemon available) -
> verify `docker compose up --build` locally before relying on it.

### Option B: Run locally with uvicorn

```powershell
pip install -r requirements.txt
python -m spacy download en_core_web_sm
uvicorn src.api.main:app --reload
```

### API endpoints

| Method | Path               | Description                                                   |
|--------|---------------------|----------------------------------------------------------------|
| GET    | `/health`           | Liveness check.                                                |
| GET    | `/version`           | API version string.                                            |
| GET    | `/info`              | Project/model metadata.                                        |
| POST   | `/upload`            | Upload a PDF/DOCX/TXT contract; extracts text and classifies it. |
| POST   | `/predict`           | `{"text": "..."}` -> predicted clause category + confidence.   |
| POST   | `/search`            | `{"query": "..."}` -> top 5 semantically similar CUAD clauses. |

`/predict` and `/upload` return `503` (not a crash) if the classifier hasn't been trained yet;
`/search` does the same if the FAISS index hasn't been built.

### Load testing

```powershell
locust -f scripts/load_test.py --host http://localhost:8000
# or headless:
locust -f scripts/load_test.py --host http://localhost:8000 --headless -u 20 -r 5 -t 60s --csv=logs/load_test
```

Load testing at just 5 concurrent users initially produced a 5-33% failure rate on `/search` -
a real race condition in the lazy-loaded FAISS/embedder singleton (one thread could observe
the index already set while the embedder was still `None`). Fixed with a lock around the whole
check-then-load block (see git history for `src/api/routes.py`); a re-run at 10 concurrent
users / 15s produced **0 failures**. `/predict` and `/search` are both CPU-bound transformer
inference, so latency scales with concurrent load on a single process (median ~4.8s at 10
concurrent users on a 16-core dev machine) - horizontal scaling (multiple uvicorn workers) or
GPU inference would be the next step for real production traffic, not something this baseline
attempts.

### Tests

```powershell
pytest tests/ -v
```

## Known limitations

- **No async task queue.** `/upload` runs OCR + classification synchronously in-request, not
  via Celery as originally scoped - fine for the small/synchronous demo use case here, but
  large scanned PDFs would block a worker for the OCR pass. `celery` stays commented out in
  `requirements.txt` until this is actually built.
- **Classifier trained on a 1000-sample subset**, not the full ~13,800-span CUAD dataset - see
  [Week 2 progress](#week-2-progress) for measured accuracy/F1 and why.
- **Model/index artifacts are split between committed and gitignored.**
  `data/raw/CUAD_v1.json` and `vector_db/cuad_embeddings.npy` / `cuad_metadata.pkl` are
  committed (needed to reproduce the FAISS index and re-run training); the trained classifier
  (`models/legal_clause_classifier/`) and the FAISS index itself
  (`vector_db/faiss_index.bin`) are gitignored binaries you regenerate locally (see "Running
  Week 2/3" above) or mount into the Docker container.
- **Docker build unverified end-to-end** in this development environment (no Docker daemon
  available) - see the note under "Running Week 4" above.