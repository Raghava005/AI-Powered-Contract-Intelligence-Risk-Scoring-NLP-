"""Predict a CUAD clause category for a piece of contract text (Week 2).

The model/tokenizer are loaded lazily and cached on first use rather than at
import time, so importing this module (e.g. from the API) doesn't crash or
pay the load cost before the trained model is actually needed - and so tests
can import it without models/legal_clause_classifier existing on disk.

CLI: python -m src.classification.predict
"""

import threading

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.classification.config import MAX_LENGTH, MODEL_SAVE_PATH

_tokenizer = None
_model = None
_load_lock = threading.Lock()


class ClassifierNotAvailableError(RuntimeError):
    """Raised when the fine-tuned clause classifier hasn't been trained yet."""


def _load():
    global _tokenizer, _model
    if _model is not None:
        return _tokenizer, _model

    # FastAPI runs sync routes in a thread pool, so concurrent first calls
    # can race here - guard the whole check-then-load with a lock so no
    # caller ever observes a tokenizer set without its model (or vice versa).
    with _load_lock:
        if _model is None:
            if not MODEL_SAVE_PATH.exists():
                raise ClassifierNotAvailableError(
                    f"{MODEL_SAVE_PATH} not found. Run `python -m src.classification.train` first."
                )

            tokenizer = AutoTokenizer.from_pretrained(str(MODEL_SAVE_PATH))
            model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_SAVE_PATH))
            model.eval()
            _tokenizer, _model = tokenizer, model

    return _tokenizer, _model


def predict_clause(text: str) -> tuple[str, float]:
    tokenizer, model = _load()

    inputs = tokenizer(
        text, return_tensors="pt", truncation=True, padding="max_length", max_length=MAX_LENGTH
    )

    with torch.no_grad():
        outputs = model(**inputs)

    probabilities = torch.softmax(outputs.logits, dim=1)
    confidence, prediction = torch.max(probabilities, dim=1)
    label = model.config.id2label[prediction.item()]

    return label, confidence.item()


def main():
    print("=" * 60)
    print("AI-Powered Contract Intelligence")
    print("Legal Clause Classification System")
    print("=" * 60)

    while True:
        print("\nEnter a legal clause for prediction.")
        print("Type 'exit' to quit.\n")

        text = input("Clause: ").strip()

        if text.lower() == "exit":
            print("\nExiting Prediction System...")
            break

        if len(text) == 0:
            print("Please enter a valid legal clause.")
            continue

        label, confidence = predict_clause(text)

        print("\nPrediction Results")
        print("-" * 60)
        print(f"Predicted Clause : {label}")
        print(f"Confidence Score : {confidence * 100:.2f}%")

        if confidence >= 0.80:
            print("Prediction Quality : High Confidence")
        elif confidence >= 0.60:
            print("Prediction Quality : Medium Confidence")
        else:
            print("Prediction Quality : Low Confidence")

        print("-" * 60)


if __name__ == "__main__":
    main()
