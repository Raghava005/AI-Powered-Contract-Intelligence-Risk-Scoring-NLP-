"""Configuration for CUAD clause semantic search (Week 3)."""

from src.common.config import PROJECT_ROOT

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

VECTOR_DB_DIR = PROJECT_ROOT / "vector_db"
EMBEDDINGS_PATH = VECTOR_DB_DIR / "cuad_embeddings.npy"
METADATA_PATH = VECTOR_DB_DIR / "cuad_metadata.pkl"
FAISS_INDEX_PATH = VECTOR_DB_DIR / "faiss_index.bin"
