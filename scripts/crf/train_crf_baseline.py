
import sys
from pathlib import Path
import pickle
import time

import sklearn_crfsuite
from seqeval.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score
)

# Make repository imports available when invoked by file path.
if not __package__:
    sys.path.insert(0, str(next(
        parent for parent in Path(__file__).resolve().parents
        if (parent / "src" / "project_paths.py").is_file()
    )))

from src.project_paths import ROOT

# Set project paths
data_dir = ROOT / "data" / "processed" / "crf"
model_dir = ROOT / "models" / "crf"
model_dir.mkdir(parents=True, exist_ok=True)

# Load the prepared training and validation data
with open(data_dir / "train.pkl", "rb") as file:
    train_data = pickle.load(file)

with open(data_dir / "validation.pkl", "rb") as file:
    val_data = pickle.load(file)

X_train = train_data["X"]
y_train = train_data["y"]

X_val = val_data["X"]
y_val = val_data["y"]

print(f"Training sentences: {len(X_train)}")
print(f"Validation sentences: {len(X_val)}")

# Configure the CRF baseline
crf = sklearn_crfsuite.CRF(
    algorithm="lbfgs",
    c1=0.1,
    c2=0.1,
    max_iterations=100,
    all_possible_transitions=True
)

# Train the model
start_time = time.perf_counter()
crf.fit(X_train, y_train)
training_time = time.perf_counter() - start_time

print(f"Training time: {training_time:.2f} seconds")

# Predict validation BIO labels
y_pred = crf.predict(X_val)

# Calculate entity-level metrics
precision = precision_score(y_val, y_pred)
recall = recall_score(y_val, y_pred)
f1 = f1_score(y_val, y_pred)

print(f"Validation precision: {precision:.4f}")
print(f"Validation recall: {recall:.4f}")
print(f"Validation F1: {f1:.4f}")

print("\nPer-entity classification report:")
print(classification_report(y_val, y_pred, digits=4))

# Save the trained CRF model
model_path = model_dir / "crf_baseline.pkl"

with open(model_path, "wb") as file:
    pickle.dump(
        crf,
        file,
        protocol=pickle.HIGHEST_PROTOCOL
    )

print(f"\nModel saved: {model_path}")
print("CRF baseline training: PASS")
