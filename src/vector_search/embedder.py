"""Sentence-embedding wrapper for CUAD clause semantic search (Week 3)."""

from src.vector_search.config import EMBEDDING_MODEL_NAME


class ContractEmbedder:
    def __init__(self):
        from sentence_transformers import SentenceTransformer

        print("Loading Sentence Transformer...")
        self.model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        print("Model Loaded Successfully!")

    def generate_embedding(self, text):
        return self.model.encode(text, convert_to_numpy=True)

    def generate_embeddings(self, texts):
        return self.model.encode(texts, convert_to_numpy=True, show_progress_bar=True)
