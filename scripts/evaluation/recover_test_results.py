
import csv
import sys
from pathlib import Path

# Make repository imports available when invoked by file path.
if not __package__:
    sys.path.insert(0, str(next(
        parent for parent in Path(__file__).resolve().parents
        if (parent / "src" / "project_paths.py").is_file()
    )))

from src.project_paths import ROOT

OUTPUT = ROOT / "results" / "final_test_run_summary.csv"

# Results transcribed from the nine successful evaluation runs.
# Four decimal places are retained for metrics reported in the
# conversation. The last run's full precision is read from its CSV.

rows = [
    {
        "model": "xlm_roberta", "seed": 42, "test_examples": 782,
        "test_loss": 0.0637, "precision": 0.8751, "recall": 0.8828,
        "f1": 0.8789, "per_f1": 0.9166, "org_f1": 0.7827,
        "loc_f1": 0.8946
    },
    {
        "model": "xlm_roberta", "seed": 123, "test_examples": 782,
        "test_loss": 0.0657, "precision": 0.8602, "recall": 0.8923,
        "f1": 0.8760, "per_f1": 0.9143, "org_f1": 0.7900,
        "loc_f1": 0.8786
    },
    {
        "model": "xlm_roberta", "seed": 456, "test_examples": 782,
        "test_loss": 0.0683, "precision": 0.8685, "recall": 0.8866,
        "f1": 0.8775, "per_f1": 0.9208, "org_f1": 0.7725,
        "loc_f1": 0.8878
    },
    {
        "model": "mdeberta", "seed": 42, "test_examples": 782,
        "test_loss": 0.0689, "precision": 0.8688, "recall": 0.8847,
        "f1": 0.8767, "per_f1": 0.9192, "org_f1": 0.7769,
        "loc_f1": 0.8843
    },
    {
        "model": "mdeberta", "seed": 123, "test_examples": 782,
        "test_loss": 0.0664, "precision": 0.8669, "recall": 0.8866,
        "f1": 0.8766, "per_f1": 0.9203, "org_f1": 0.7865,
        "loc_f1": 0.8727
    },
    {
        "model": "mdeberta", "seed": 456, "test_examples": 782,
        "test_loss": 0.0657, "precision": 0.8670, "recall": 0.8879,
        "f1": 0.8773, "per_f1": 0.9209, "org_f1": 0.7801,
        "loc_f1": 0.8807
    },
    {
        "model": "sealion_modernbert", "seed": 42, "test_examples": 782,
        "test_loss": 0.0792, "precision": 0.8322, "recall": 0.8797,
        "f1": 0.8553, "per_f1": 0.9115, "org_f1": 0.7459,
        "loc_f1": 0.8476
    },
    {
        "model": "sealion_modernbert", "seed": 123, "test_examples": 782,
        "test_loss": 0.0719, "precision": 0.8330, "recall": 0.8721,
        "f1": 0.8521, "per_f1": 0.9096, "org_f1": 0.7239,
        "loc_f1": 0.8633
    },
]

# Preserve the full-precision final run from the existing CSV.
with open(OUTPUT, "r", newline="", encoding="utf-8") as file:
    existing = list(csv.DictReader(file))

if len(existing) != 1:
    raise RuntimeError(
        "Expected exactly one existing run (SEA-LION Seed 456). "
        "Recovery stopped to avoid overwriting unexpected data."
    )

last_run = existing[0]

if last_run["model"] != "sealion_modernbert" or int(last_run["seed"]) != 456:
    raise RuntimeError("Existing CSV does not contain the expected final run.")

# Reuse all existing fields and add the eight recovered runs.
fieldnames = list(last_run.keys())

def make_row(source):
    row = {key: "" for key in fieldnames}
    for key, value in source.items():
        if key in row:
            row[key] = value
    return row

recovered = [make_row(row) for row in rows]
recovered.append(last_run)

with open(OUTPUT, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(recovered)

print("RECOVERY COMPLETED")
print("Total runs:", len(recovered))

for row in recovered:
    print(
        row["model"],
        "Seed", row["seed"],
        "F1 =", row["f1"]
    )

print("\nSaved:", OUTPUT)
