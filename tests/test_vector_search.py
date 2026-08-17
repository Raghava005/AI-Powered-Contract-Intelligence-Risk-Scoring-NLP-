import numpy as np
import pytest

faiss = pytest.importorskip("faiss")


def test_faiss_flat_index_round_trip(tmp_path):
    """Index build/search logic, isolated from the real embedding model."""
    rng = np.random.default_rng(42)
    embeddings = rng.random((20, 8), dtype="float32")

    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)

    index_path = tmp_path / "test_index.bin"
    faiss.write_index(index, str(index_path))

    reloaded = faiss.read_index(str(index_path))
    assert reloaded.ntotal == 20

    distances, indices = reloaded.search(embeddings[:1], 3)
    # A vector's nearest neighbor in its own index is itself, at distance 0.
    assert indices[0][0] == 0
    assert distances[0][0] == pytest.approx(0.0, abs=1e-5)


def test_contract_embedder_generates_fixed_size_vectors():
    pytest.importorskip("sentence_transformers")
    from src.vector_search.embedder import ContractEmbedder

    embedder = ContractEmbedder()
    vector = embedder.generate_embedding("This Agreement shall automatically renew.")

    assert vector.shape == (384,)  # all-MiniLM-L6-v2 embedding dimension


def test_search_load_index_raises_when_missing(monkeypatch, tmp_path):
    import src.vector_search.config as vs_config
    import src.vector_search.search as search

    monkeypatch.setattr(vs_config, "FAISS_INDEX_PATH", tmp_path / "missing.bin")
    monkeypatch.setattr(search, "FAISS_INDEX_PATH", tmp_path / "missing.bin")

    with pytest.raises(RuntimeError):
        search.load_index()
