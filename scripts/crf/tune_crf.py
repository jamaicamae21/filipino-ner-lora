
import sys
from pathlib import Path
from itertools import product
import csv
import json
import pickle
import time

import sklearn_crfsuite
from seqeval.metrics import precision_score, recall_score, f1_score
from seqeval.scheme import IOB2

# Make repository imports available when invoked by file path.
if not __package__:
    sys.path.insert(0, str(next(
        parent for parent in Path(__file__).resolve().parents
        if (parent / "src" / "project_paths.py").is_file()
    )))

from src.project_paths import CRF_RESULTS_DIR, ROOT

data_dir = ROOT / "data" / "processed" / "crf"
model_dir = ROOT / "models" / "crf"
results_dir = CRF_RESULTS_DIR

model_dir.mkdir(parents=True, exist_ok=True)
results_dir.mkdir(parents=True, exist_ok=True)

# Load only training and validation data
with open(data_dir / "train.pkl", "rb") as file:
    train_data = pickle.load(file)

with open(data_dir / "validation.pkl", "rb") as file:
    val_data = pickle.load(file)

X_train = train_data["X"]
y_train = train_data["y"]
X_val = val_data["X"]
y_val = val_data["y"]

c1_values = [0.01, 0.1, 0.5]
c2_values = [0.01, 0.1, 0.5]

results = []
best_f1 = -1.0
best_config = None
best_model = None

for run_number, (c1, c2) in enumerate(
    product(c1_values, c2_values), start=1
):
    crf = sklearn_crfsuite.CRF(
        algorithm="lbfgs",
        c1=c1,
        c2=c2,
        max_iterations=100,
        all_possible_transitions=True
    )

    start_time = time.perf_counter()
    crf.fit(X_train, y_train)
    training_time = time.perf_counter() - start_time

    y_pred = crf.predict(X_val)

    precision = precision_score(
        y_val, y_pred, mode="strict", scheme=IOB2
    )
    recall = recall_score(
        y_val, y_pred, mode="strict", scheme=IOB2
    )
    f1 = f1_score(
        y_val, y_pred, mode="strict", scheme=IOB2
    )

    result = {
        "run": run_number,
        "c1": c1,
        "c2": c2,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "training_seconds": round(training_time, 2),
        "iterations": int(crf.training_log_.last_iteration["num"])
    }
    results.append(result)

    print(
        f"Run {run_number}/9 | "
        f"c1={c1}, c2={c2} | "
        f"F1={f1:.4f} | "
        f"Time={training_time:.2f}s"
    )

    # Retain the first model in case of an F1 tie
    if f1 > best_f1:
        best_f1 = f1
        best_config = result.copy()
        best_model = crf

# Save the complete hyperparameter search results
csv_path = results_dir / "crf_tuning_results.csv"

with open(csv_path, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

# Save the best validation-selected model
best_model_path = model_dir / "crf_tuned.pkl"

with open(best_model_path, "wb") as file:
    pickle.dump(
        best_model,
        file,
        protocol=pickle.HIGHEST_PROTOCOL
    )

config_path = results_dir / "crf_best_config.json"

with open(config_path, "w", encoding="utf-8") as file:
    json.dump(
        {
            "selection_metric": "validation_strict_IOB2_f1",
            "best_config": best_config,
            "search_results": results
        },
        file,
        indent=2
    )

print(f"\nBest c1: {best_config['c1']}")
print(f"Best c2: {best_config['c2']}")
print(f"Best validation F1: {best_f1:.4f}")
print(f"Best model saved: {best_model_path}")
print(f"Tuning results saved: {csv_path}")
print("CRF hyperparameter tuning: PASS")
