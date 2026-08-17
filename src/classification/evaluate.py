"""Evaluate the fine-tuned clause classifier on a held-out test split (Week 2).

Uses the same seeded dataset split as train.py, so the test set here is the
same test set held out during training (not re-sampled).

Run: python -m src.classification.evaluate
"""

import json
import random

import numpy as np
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer

from src.classification.config import (
    MAX_LENGTH,
    MODEL_SAVE_PATH,
    RANDOM_SEED,
    TEST_SPLIT,
    TRAIN_SPLIT,
    VALIDATION_SPLIT,
)
from src.classification.dataset import encode_labels, load_cuad_dataset
from src.common.config import PROJECT_ROOT

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="weighted", zero_division=0
    )
    accuracy = accuracy_score(labels, predictions)
    return {"accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1}


def main():
    from src.classification.config import DATASET_PATH, MAX_TRAIN_SAMPLES, USE_SUBSET

    print("=" * 60)
    print("Loading Official CUAD Dataset...")
    print("=" * 60)

    dataset = load_cuad_dataset(DATASET_PATH)
    dataset, label2id, id2label = encode_labels(dataset)
    print(f"Total Samples : {len(dataset)}")
    print(f"Total Labels  : {len(label2id)}")

    if USE_SUBSET:
        # Same first-N-samples slice as train.py, so the seeded split below
        # reproduces the exact held-out test set the model never trained on.
        dataset = dataset[:MAX_TRAIN_SAMPLES]
        print(f"\nUsing Subset : {len(dataset)} samples")

    hf_dataset = Dataset.from_list(dataset)
    hf_dataset = hf_dataset.rename_column("label_id", "labels")

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_SAVE_PATH))

    def tokenize(example):
        return tokenizer(
            example["text"], truncation=True, padding="max_length", max_length=MAX_LENGTH
        )

    tokenized_dataset = hf_dataset.map(tokenize)
    tokenized_dataset = tokenized_dataset.remove_columns(["text", "label"])

    train_test = tokenized_dataset.train_test_split(test_size=(1 - TRAIN_SPLIT), seed=RANDOM_SEED)
    temp = train_test["test"].train_test_split(
        test_size=TEST_SPLIT / (VALIDATION_SPLIT + TEST_SPLIT), seed=RANDOM_SEED
    )
    test_dataset = temp["test"]
    print(f"\nTest Samples : {len(test_dataset)}")

    print("\nLoading Trained Model...\n")
    model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_SAVE_PATH))

    trainer = Trainer(model=model, compute_metrics=compute_metrics)

    print("=" * 60)
    print("Evaluating Model...")
    print("=" * 60)

    results = trainer.predict(test_dataset)
    predictions = np.argmax(results.predictions, axis=1)
    labels = results.label_ids
    metrics = compute_metrics((results.predictions, labels))

    print("\nEvaluation Results")
    print("=" * 60)
    print(f"Accuracy  : {metrics['accuracy']:.4f}")
    print(f"Precision : {metrics['precision']:.4f}")
    print(f"Recall    : {metrics['recall']:.4f}")
    print(f"F1 Score  : {metrics['f1']:.4f}")

    print("\nClassification Report")
    print("=" * 60)
    print(classification_report(labels, predictions, zero_division=0))

    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(exist_ok=True)
    with open(results_dir / "evaluation_results.json", "w") as f:
        json.dump(metrics, f, indent=4)

    print("\nResults saved to:")
    print(results_dir / "evaluation_results.json")


if __name__ == "__main__":
    main()
