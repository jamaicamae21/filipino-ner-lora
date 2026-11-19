
import sys
from pathlib import Path
from collections import defaultdict
import csv
import json

# Make repository imports available when invoked by file path.
if not __package__:
    sys.path.insert(0, str(next(
        parent for parent in Path(__file__).resolve().parents
        if (parent / "src" / "project_paths.py").is_file()
    )))

from src.project_paths import CRF_RESULTS_DIR

results_dir = CRF_RESULTS_DIR

with open(
    results_dir / "test_classified_errors.json",
    encoding="utf-8"
) as file:
    records = json.load(file)

# Group error examples by category
grouped = defaultdict(list)

for record in records:
    for error in record["errors"]:
        grouped[error["category"]].append({
            "sentence_id": record["id"],
            "sentence": record["sentence"],
            "category": error["category"],
            "gold_text": (
                error["gold"]["text"]
                if error["gold"] else ""
            ),
            "gold_type": (
                error["gold"]["type"]
                if error["gold"] else ""
            ),
            "predicted_text": (
                error["predicted"]["text"]
                if error["predicted"] else ""
            ),
            "predicted_type": (
                error["predicted"]["type"]
                if error["predicted"] else ""
            )
        })

categories = [
    "type_error",
    "boundary_error",
    "missed",
    "spurious"
]

# Select up to five examples per category
selected = []

for category in categories:
    examples = grouped[category][:5]
    selected.extend(examples)

    print(f"\n{category}: {len(grouped[category])} total")

    for example in examples:
        print(f"Sentence ID: {example['sentence_id']}")
        print(
            f"Gold: {example['gold_text']} "
            f"({example['gold_type']})"
        )
        print(
            f"Predicted: {example['predicted_text']} "
            f"({example['predicted_type']})"
        )

output_path = results_dir / "test_error_examples_table.csv"

with open(
    output_path, "w", newline="", encoding="utf-8-sig"
) as file:
    writer = csv.DictWriter(
        file,
        fieldnames=[
            "sentence_id",
            "sentence",
            "category",
            "gold_text",
            "gold_type",
            "predicted_text",
            "predicted_type"
        ]
    )
    writer.writeheader()
    writer.writerows(selected)

print(f"\nExamples exported: {len(selected)}")
print(f"Saved: {output_path}")
print("CRF qualitative error export: PASS")
