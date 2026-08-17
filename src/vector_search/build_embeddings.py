"""Generate sentence embeddings for every CUAD clause span (Week 3).

Run: python -m src.vector_search.build_embeddings
"""

import pickle

import numpy as np

from src.classification.config import DATASET_PATH
from src.classification.dataset import load_cuad_dataset
from src.vector_search.config import EMBEDDINGS_PATH, METADATA_PATH, VECTOR_DB_DIR
from src.vector_search.embedder import ContractEmbedder


def main():
    print("=" * 60)
    print("Generating Contract Embeddings")
    print("=" * 60)

    dataset = load_cuad_dataset(DATASET_PATH)
    print(f"Loaded {len(dataset)} clauses")

    texts = [sample["text"] for sample in dataset]

    embedder = ContractEmbedder()
    embeddings = embedder.generate_embeddings(texts)
    print(f"\nEmbedding Shape : {embeddings.shape}")

    VECTOR_DB_DIR.mkdir(parents=True, exist_ok=True)
    np.save(EMBEDDINGS_PATH, embeddings)

    with open(METADATA_PATH, "wb") as f:
        pickle.dump(dataset, f)

    print("\nEmbeddings Saved Successfully!")
    print(f"Location : {VECTOR_DB_DIR}")


if __name__ == "__main__":
    main()
