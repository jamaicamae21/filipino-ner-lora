
import sys
from pathlib import Path
import json
import pickle
import time

import numpy as np
from datasets import load_dataset
from seqeval.metrics import (
    classification_report,
    precision_score,
    recall_score,
    f1_score
)
from seqeval.scheme import IOB2

# Make repository imports available when invoked by file path.
if not __package__:
    sys.path.insert(0, str(next(
        parent for parent in Path(__file__).resolve().parents
        if (parent / "src" / "project_paths.py").is_file()
    )))

from src.project_paths import CRF_RESULTS_DIR, ROOT

def json_converter(obj):
    """Convert NumPy values to JSON-compatible types."""
    if isinstance(obj, np.integer):
        return int(obj)

    if isinstance(obj, np.floating):
        return float(obj)

    if isinstance(obj, np.ndarray):
        return obj.tolist()

    raise TypeError(f"Cannot serialize {type(obj).__name__}")


data_dir = ROOT / "data" / "processed" / "crf"
model_path = ROOT / "models" / "crf" / "crf_tuned.pkl"
results_dir = CRF_RESULTS_DIR

results_dir.mkdir(parents=True, exist_ok=True)

# Load the validation-selected CRF model
with open(model_path, "rb") as file:
    crf = pickle.load(file)

# Load the held-out test features and labels
with open(data_dir / "test.pkl", "rb") as file:
    test_data = pickle.load(file)

X_test = test_data["X"]
y_true = test_data["y"]

# Load original sentence IDs and tokens for error analysis
dataset = load_dataset("ljvmiranda921/tlunified-ner")
original_test = dataset["test"]

assert len(X_test) == len(y_true) == len(original_test)

# Measure prediction time, excluding dataset and model loading
start_time = time.perf_counter()
y_pred = crf.predict(X_test)
inference_seconds = time.perf_counter() - start_time

# Verify token-level alignment
for tokens, gold, predicted in zip(
    original_test["tokens"], y_true, y_pred
):
    assert len(tokens) == len(gold) == len(predicted)

# Compute strict IOB2 entity-level metrics
metrics = {
    "model": "CRF",
    "split": "test",
    "evaluation": "seqeval_strict_IOB2",
    "hyperparameters": {
        "algorithm": "lbfgs",
        "c1": 0.01,
        "c2": 0.1,
        "max_iterations": 100,
        "all_possible_transitions": True
    },
    "precision": precision_score(
        y_true, y_pred, mode="strict", scheme=IOB2
    ),
    "recall": recall_score(
        y_true, y_pred, mode="strict", scheme=IOB2
    ),
    "f1": f1_score(
        y_true, y_pred, mode="strict", scheme=IOB2
    ),
    "inference_seconds": inference_seconds,
    "test_sentences": len(X_test),
    "test_tokens": sum(len(sequence) for sequence in y_true),
    "per_entity": classification_report(
        y_true,
        y_pred,
        mode="strict",
        scheme=IOB2,
        output_dict=True
    )
}

# Store sentence-level predictions for later error analysis
predictions = []

for example, gold, predicted in zip(
    original_test, y_true, y_pred
):
    predictions.append({
        "id": example["id"],
        "tokens": example["tokens"],
        "gold_tags": gold,
        "predicted_tags": list(predicted)
    })

predictions_path = results_dir / "test_predictions.json"
metrics_path = results_dir / "test_metrics.json"

with open(predictions_path, "w", encoding="utf-8") as file:
    json.dump(
        predictions,
        file,
        ensure_ascii=False,
        indent=2,
        default=json_converter
    )

with open(metrics_path, "w", encoding="utf-8") as file:
    json.dump(
        metrics,
        file,
        ensure_ascii=False,
        indent=2,
        default=json_converter
    )

print(f"Test sentences: {len(X_test)}")
print(f"Test tokens: {metrics['test_tokens']}")
print(f"Test precision: {metrics['precision']:.4f}")
print(f"Test recall: {metrics['recall']:.4f}")
print(f"Test F1: {metrics['f1']:.4f}")
print(f"Inference time: {inference_seconds:.4f} seconds")

print("\nPer-entity classification report:")
print(
    classification_report(
        y_true,
        y_pred,
        mode="strict",
        scheme=IOB2,
        digits=4
    )
)

print(f"Predictions saved: {predictions_path}")
print(f"Metrics saved: {metrics_path}")
print("CRF final test evaluation: PASS")
