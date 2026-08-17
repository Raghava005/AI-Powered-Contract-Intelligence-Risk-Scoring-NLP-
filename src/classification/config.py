"""Configuration for legal clause classification (Week 2).

Paths are resolved from PROJECT_ROOT (see src/common/config.py) rather than
left as bare relative strings, so training/evaluation/prediction work the
same whether invoked as `python -m src.classification.train` from the repo
root or imported from the API running in a container with a different cwd.
"""

from src.common.config import PROJECT_ROOT

# -----------------------------
# Model Configuration
# -----------------------------

MODEL_NAME = "distilroberta-base"

# -----------------------------
# Dataset Paths
# -----------------------------

DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "CUAD_v1.json"
PROCESSED_DATASET_PATH = PROJECT_ROOT / "data" / "processed"

# -----------------------------
# Model Save Path
# -----------------------------

MODEL_SAVE_PATH = PROJECT_ROOT / "models" / "legal_clause_classifier"

# -----------------------------
# Training Parameters
# -----------------------------

MAX_LENGTH = 256
BATCH_SIZE = 4
LEARNING_RATE = 2e-5
EPOCHS = 3
RANDOM_SEED = 42

# -----------------------------
# Dataset Split
# -----------------------------

TRAIN_SPLIT = 0.8
VALIDATION_SPLIT = 0.1
TEST_SPLIT = 0.1

# ============================================================
# Training Dataset Configuration
# ============================================================
# CUAD's full clause-span dataset (~13k answer spans across 41 categories)
# fine-tuned end-to-end is impractical on a laptop CPU. Training on a fixed
# subset keeps this a reproducible Week 2 baseline, mirroring the Week 1 NER
# baseline's scope (see src/ner/train_baseline_ner.py).

USE_SUBSET = True
MAX_TRAIN_SAMPLES = 1000
