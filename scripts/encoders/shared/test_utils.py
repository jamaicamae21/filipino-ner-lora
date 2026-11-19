
import torch
import sys
from pathlib import Path

# Make repository imports available when invoked by file path.
if not __package__:
    sys.path.insert(0, str(next(
        parent for parent in Path(__file__).resolve().parents
        if (parent / "src" / "project_paths.py").is_file()
    )))

from src.project_paths import ROOT

from src.utils import (
    LABELS,
    LABEL2ID,
    ID2LABEL,
    set_random_seed,
    extract_entities,
    compute_entity_metrics,
)

print("Testing shared utilities...")

# Test label mappings
assert len(LABELS) == 7
assert LABEL2ID["B-PER"] == 1
assert ID2LABEL[1] == "B-PER"
print("[PASS] Label mappings")

# Test random seed
set_random_seed(42)
first_random = torch.rand(1).item()

set_random_seed(42)
second_random = torch.rand(1).item()

assert first_random == second_random
print("[PASS] Random seed reproducibility")

# Test BIO entity extraction
sample_labels = [
    "B-PER",
    "I-PER",
    "O",
    "B-ORG",
    "I-ORG",
]

entities = extract_entities(sample_labels)

assert entities == {
    ("PER", 0, 1),
    ("ORG", 3, 4),
}
print("[PASS] BIO entity extraction")

# Test entity-level metrics
references = [
    [1, 2, 0, 3, 4],
]

predictions = [
    [1, 2, 0, 3, 4],
]

metrics = compute_entity_metrics(predictions, references)

assert metrics["precision"] == 1.0
assert metrics["recall"] == 1.0
assert metrics["f1"] == 1.0

print("[PASS] Entity-level metrics")
print("Metrics:", metrics)

print("\nAll utility tests passed!")
