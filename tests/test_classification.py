import pytest

pytest.importorskip("transformers")

from src.classification.config import MODEL_SAVE_PATH
from src.classification.dataset import clean_text, encode_labels, load_cuad_dataset
from src.common.config import SAMPLE_DIR

FIXTURE_PATH = SAMPLE_DIR / "mini_cuad.json"


def test_clean_text_normalizes_whitespace():
    assert clean_text("  Hello\n\tworld  ") == "Hello world"


def test_load_cuad_dataset_flattens_answer_spans():
    dataset = load_cuad_dataset(FIXTURE_PATH)

    assert len(dataset) > 0
    assert all({"text", "label"} <= sample.keys() for sample in dataset)
    labels = {sample["label"] for sample in dataset}
    assert "Parties" in labels


def test_encode_labels_assigns_consistent_ids():
    dataset = load_cuad_dataset(FIXTURE_PATH)
    dataset, label2id, id2label = encode_labels(dataset)

    assert len(label2id) == len(set(sample["label"] for sample in dataset))
    for sample in dataset:
        assert id2label[sample["label_id"]] == sample["label"]


def test_predict_clause_or_reports_unavailable():
    from src.classification.predict import ClassifierNotAvailableError, predict_clause

    if MODEL_SAVE_PATH.exists():
        label, confidence = predict_clause(
            "This Agreement shall automatically renew for successive one-year terms."
        )
        assert isinstance(label, str) and label
        assert 0.0 <= confidence <= 1.0
    else:
        with pytest.raises(ClassifierNotAvailableError):
            predict_clause("This Agreement shall automatically renew.")
