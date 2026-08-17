import pytest

fastapi_testclient = pytest.importorskip("fastapi.testclient")

from src.classification.config import MODEL_SAVE_PATH  # noqa: E402
from src.vector_search.config import FAISS_INDEX_PATH  # noqa: E402
from src.api.main import app  # noqa: E402

client = fastapi_testclient.TestClient(app)


def test_home_and_health():
    assert client.get("/").status_code == 200

    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_version_and_info():
    assert client.get("/version").status_code == 200

    info = client.get("/info").json()
    assert info["project"] == "AI-Powered Contract Intelligence"
    assert info["vector_database"] == "FAISS"


def test_search_matches_index_availability():
    response = client.post("/search", json={"query": "automatic renewal of the contract"})

    if FAISS_INDEX_PATH.exists():
        assert response.status_code == 200
        body = response.json()
        assert body["query"] == "automatic renewal of the contract"
        assert len(body["results"]) == 5
        assert all({"label", "similarity", "text"} <= r.keys() for r in body["results"])
    else:
        assert response.status_code == 503


def test_predict_matches_classifier_availability():
    response = client.post("/predict", json={"text": "This Agreement shall automatically renew."})

    if MODEL_SAVE_PATH.exists():
        assert response.status_code == 200
        body = response.json()
        assert isinstance(body["label"], str)
        assert 0.0 <= body["confidence"] <= 1.0
    else:
        assert response.status_code == 503


def test_upload_rejects_unsupported_extension():
    response = client.post(
        "/upload",
        files={"file": ("contract.exe", b"not a contract", "application/octet-stream")},
    )
    assert response.status_code == 400


def test_upload_txt_file_end_to_end():
    response = client.post(
        "/upload",
        files={
            "file": (
                "sample.txt",
                b"This Agreement shall automatically renew each year.",
                "text/plain",
            )
        },
    )

    if MODEL_SAVE_PATH.exists():
        assert response.status_code == 200
        body = response.json()
        assert body["filename"] == "sample.txt"
        assert body["status"] == "processed"
    else:
        assert response.status_code == 503
