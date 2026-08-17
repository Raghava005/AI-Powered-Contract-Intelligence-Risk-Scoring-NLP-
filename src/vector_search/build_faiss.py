"""Build a FAISS flat-L2 index from precomputed clause embeddings (Week 3).

Run: python -m src.vector_search.build_faiss
"""

import numpy as np

from src.vector_search.config import EMBEDDINGS_PATH, FAISS_INDEX_PATH, VECTOR_DB_DIR


def main():
    import faiss

    print("=" * 60)
    print("Building FAISS Vector Database")
    print("=" * 60)

    embeddings = np.load(EMBEDDINGS_PATH).astype("float32")
    print(f"Loaded Embeddings: {embeddings.shape}")

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    print(f"Indexed Vectors: {index.ntotal}")

    VECTOR_DB_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(FAISS_INDEX_PATH))

    print("\nFAISS Index Saved Successfully!")
    print(f"Saved to: {FAISS_INDEX_PATH}")


if __name__ == "__main__":
    main()
