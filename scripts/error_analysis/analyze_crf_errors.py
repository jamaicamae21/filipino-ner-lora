
import sys
from pathlib import Path
from collections import Counter
import json

from seqeval.metrics.sequence_labeling import get_entities

# Make repository imports available when invoked by file path.
if not __package__:
    sys.path.insert(0, str(next(
        parent for parent in Path(__file__).resolve().parents
        if (parent / "src" / "project_paths.py").is_file()
    )))

from src.project_paths import CRF_RESULTS_DIR

results_dir = CRF_RESULTS_DIR

with open(
    results_dir / "test_predictions.json",
    "r",
    encoding="utf-8"
) as file:
    predictions = json.load(file)


def extract_entities(tags):
    """Return (entity_type, start, end) for each BIO entity."""
    return set(get_entities(tags))


counts = Counter()
errors = []

for record in predictions:
    tokens = record["tokens"]
    gold = extract_entities(record["gold_tags"])
    predicted = extract_entities(record["predicted_tags"])

    correct = gold & predicted
    missed = gold - predicted
    spurious = predicted - gold

    for entity_type, start, end in correct:
        counts[f"{entity_type}_correct"] += 1

    for entity_type, start, end in missed:
        counts[f"{entity_type}_missed"] += 1

    for entity_type, start, end in spurious:
        counts[f"{entity_type}_spurious"] += 1

    if missed or spurious:
        errors.append({
            "id": record["id"],
            "sentence": " ".join(tokens),
            "missed": [
                {
                    "type": entity_type,
                    "text": " ".join(tokens[start:end + 1]),
                    "start": start,
                    "end": end
                }
                for entity_type, start, end in sorted(missed)
            ],
            "spurious": [
                {
                    "type": entity_type,
                    "text": " ".join(tokens[start:end + 1]),
                    "start": start,
                    "end": end
                }
                for entity_type, start, end in sorted(spurious)
            ]
        })

summary = {
    "split": "test",
    "evaluation": "exact_match_entities",
    "correct": sum(
        count for key, count in counts.items()
        if key.endswith("_correct")
    ),
    "missed": sum(
        count for key, count in counts.items()
        if key.endswith("_missed")
    ),
    "spurious": sum(
        count for key, count in counts.items()
        if key.endswith("_spurious")
    ),
    "per_entity": dict(counts),
    "sentences_with_errors": len(errors)
}

with open(
    results_dir / "test_error_summary.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(summary, file, ensure_ascii=False, indent=2)

with open(
    results_dir / "test_error_examples.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(errors, file, ensure_ascii=False, indent=2)

print(f"Correct entities: {summary['correct']}")
print(f"Missed entities: {summary['missed']}")
print(f"Spurious entities: {summary['spurious']}")
print(f"Sentences with errors: {len(errors)}")

print("\nPer-entity error counts:")
for entity_type in ["PER", "ORG", "LOC"]:
    print(
        f"{entity_type}: "
        f"Correct={counts[f'{entity_type}_correct']}, "
        f"Missed={counts[f'{entity_type}_missed']}, "
        f"Spurious={counts[f'{entity_type}_spurious']}"
    )

print("\nFirst three error examples:")
for error in errors[:3]:
    print(f"\nSentence: {error['sentence']}")
    print(f"Missed: {error['missed']}")
    print(f"Spurious: {error['spurious']}")

print("\nCRF error analysis: PASS")
