
import sys
from pathlib import Path
from collections import Counter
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

category_counts = Counter()
missed_by_type = Counter()
spurious_by_type = Counter()
type_confusions = Counter()
boundary_patterns = Counter()

for record in records:
    for error in record["errors"]:
        category = error["category"]
        gold = error["gold"]
        predicted = error["predicted"]

        category_counts[category] += 1

        if category == "missed":
            missed_by_type[gold["type"]] += 1

        elif category == "spurious":
            spurious_by_type[predicted["type"]] += 1

        elif category == "type_error":
            pair = (gold["type"], predicted["type"])
            type_confusions[pair] += 1

        elif category == "boundary_error":
            if gold["type"] == predicted["type"]:
                pattern = f"{gold['type']}: same type"
            else:
                pattern = (
                    f"{gold['type']} -> {predicted['type']}"
                )

            boundary_patterns[pattern] += 1

print("Error category totals:")
for category, count in category_counts.items():
    print(f"{category}: {count}")

print("\nMissed entities by type:")
for entity_type, count in missed_by_type.most_common():
    print(f"{entity_type}: {count}")

print("\nSpurious entities by type:")
for entity_type, count in spurious_by_type.most_common():
    print(f"{entity_type}: {count}")

print("\nEntity-type confusions:")
for (gold_type, pred_type), count in type_confusions.most_common():
    print(f"{gold_type} -> {pred_type}: {count}")

print("\nBoundary error patterns:")
for pattern, count in boundary_patterns.most_common():
    print(f"{pattern}: {count}")

output_path = results_dir / "test_error_patterns.csv"

rows = []

for (gold_type, pred_type), count in type_confusions.items():
    rows.append({
        "category": "type_error",
        "gold_type": gold_type,
        "predicted_type": pred_type,
        "count": count
    })

for entity_type, count in missed_by_type.items():
    rows.append({
        "category": "missed",
        "gold_type": entity_type,
        "predicted_type": "",
        "count": count
    })

for entity_type, count in spurious_by_type.items():
    rows.append({
        "category": "spurious",
        "gold_type": "",
        "predicted_type": entity_type,
        "count": count
    })

with open(output_path, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=[
            "category",
            "gold_type",
            "predicted_type",
            "count"
        ]
    )
    writer.writeheader()
    writer.writerows(rows)

assert sum(category_counts.values()) == 372
assert sum(type_confusions.values()) == 15
assert sum(boundary_patterns.values()) == 59

print(f"\nSaved: {output_path}")
print("CRF error pattern analysis: PASS")
