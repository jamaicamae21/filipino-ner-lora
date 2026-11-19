
import sys
from pathlib import Path
import json
import pickle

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
    """Convert NumPy data types into JSON-compatible values."""
    if isinstance(obj, np.integer):
        return int(obj)

    if isinstance(obj, np.floating):
        return float(obj)

    if isinstance(obj, np.ndarray):
        return obj.tolist()

    raise TypeError(
        f"Object of type {type(obj).__name__} is not JSON serializable"
    )


# Set project paths
data_dir = ROOT / "data" / "processed" / "crf"
model_path = ROOT / "models" / "crf" / "crf_baseline.pkl"

results_dir = CRF_RESULTS_DIR
results_dir.mkdir(parents=True, exist_ok=True)

# Load the trained CRF and validation features
with open(model_path, "rb") as file:
    crf = pickle.load(file)

with open(data_dir / "validation.pkl", "rb") as file:
    validation = pickle.load(file)

# Load original tokens for error analysis
dataset = load_dataset("ljvmiranda921/tlunified-ner")
original_validation = dataset["validation"]

X_val = validation["X"]
y_true = validation["y"]
y_pred = crf.predict(X_val)

# Verify sentence and token alignment
assert len(X_val) == len(y_true) == len(y_pred)
assert len(y_pred) == len(original_validation)

for tokens, gold, predicted in zip(
    original_validation["tokens"], y_true, y_pred
):
    assert len(tokens) == len(gold) == len(predicted)

# Calculate strict IOB2 entity-level metrics
metrics = {
    "model": "CRF",
    "split": "validation",
    "evaluation": "seqeval_strict_IOB2",
    "precision": precision_score(
        y_true,
        y_pred,
        mode="strict",
        scheme=IOB2
    ),
    "recall": recall_score(
        y_true,
        y_pred,
        mode="strict",
        scheme=IOB2
    ),
    "f1": f1_score(
        y_true,
        y_pred,
        mode="strict",
        scheme=IOB2
    ),
    "per_entity": classification_report(
        y_true,
        y_pred,
        mode="strict",
        scheme=IOB2,
        output_dict=True
    )
}

# Save predictions with original sentence IDs and tokens
predictions = []

for example, gold, predicted in zip(
    original_validation, y_true, y_pred
):
    predictions.append({
        "id": example["id"],
        "tokens": example["tokens"],
        "gold_tags": gold,
        "predicted_tags": list(predicted)
    })

predictions_path = results_dir / "validation_predictions.json"
metrics_path = results_dir / "validation_metrics.json"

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

# Display validation results
print(f"Validation precision: {metrics['precision']:.4f}")
print(f"Validation recall: {metrics['recall']:.4f}")
print(f"Validation F1: {metrics['f1']:.4f}")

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

print(f"Prediction records: {len(predictions)}")
print(f"Predictions saved: {predictions_path}")
print(f"Metrics saved: {metrics_path}")
print("CRF validation evaluation: PASS")
