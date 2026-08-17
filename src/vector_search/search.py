"""Interactive semantic search over CUAD clauses (Week 3).

Run: python -m src.vector_search.search
"""

import pickle

import numpy as np

from src.vector_search.config import FAISS_INDEX_PATH, METADATA_PATH
from src.vector_search.embedder import ContractEmbedder


def load_index():
    import faiss

    index = faiss.read_index(str(FAISS_INDEX_PATH))
    with open(METADATA_PATH, "rb") as f:
        metadata = pickle.load(f)
    return index, metadata


def main():
    print("=" * 60)
    print("Semantic Contract Search")
    print("=" * 60)

    index, metadata = load_index()
    print(f"Indexed Clauses : {len(metadata)}")

    embedder = ContractEmbedder()
    print("\nSystem Ready!")

    while True:
        print("\nEnter search query (or type 'exit')")
        query = input(">> ").strip()

        if query.lower() == "exit":
            print("\nExiting Semantic Search...")
            break

        if not query:
            continue

        query_embedding = np.array([embedder.generate_embedding(query)], dtype="float32")
        distances, indices = index.search(query_embedding, 5)

        print("\nTop 5 Results")
        print("=" * 60)

        for rank, idx in enumerate(indices[0], start=1):
            clause = metadata[idx]
            similarity = 1 / (1 + distances[0][rank - 1])

            print(f"\nResult {rank}")
            print("-" * 60)
            print(f"Label      : {clause['label']}")
            print(f"Similarity : {similarity:.4f}")
            print(f"Clause:\n{clause['text']}")


if __name__ == "__main__":
    main()
