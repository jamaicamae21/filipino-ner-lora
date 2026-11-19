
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
    encoding="utf-8"
) as file:
    records = json.load(file)


def extract(tags):
    return [
        (entity_type, start, end)
        for entity_type, start, end in get_entities(tags)
    ]


def overlaps(a, b):
    return a[1] <= b[2] and b[1] <= a[2]


def entity_info(entity, tokens):
    entity_type, start, end = entity

    return {
        "type": entity_type,
        "start": start,
        "end": end,
        "text": " ".join(tokens[start:end + 1])
    }


counts = Counter()
classified_errors = []

for record in records:
    tokens = record["tokens"]
    gold = extract(record["gold_tags"])
    pred = extract(record["predicted_tags"])

    remaining_gold = set(range(len(gold)))
    remaining_pred = set(range(len(pred)))

    # Remove exact matches first
    for gi in sorted(remaining_gold):
        for pi in sorted(remaining_pred):
            if gold[gi] == pred[pi]:
                remaining_gold.remove(gi)
                remaining_pred.remove(pi)
                counts["correct"] += 1
                break

    pairs = []

    # Pair identical spans with incorrect entity types
    for gi in sorted(remaining_gold):
        for pi in sorted(remaining_pred):
            if gold[gi][1:] == pred[pi][1:]:
                pairs.append((gi, pi, "type_error"))
                remaining_gold.remove(gi)
                remaining_pred.remove(pi)
                break

    # Pair overlapping spans, preferring greatest overlap
    candidates = []

    for gi in remaining_gold:
        for pi in remaining_pred:
            if overlaps(gold[gi], pred[pi]):
                overlap_size = (
                    min(gold[gi][2], pred[pi][2])
                    - max(gold[gi][1], pred[pi][1])
                    + 1
                )
                candidates.append((overlap_size, gi, pi))

    for _, gi, pi in sorted(
        candidates,
        key=lambda item: (-item[0], item[1], item[2])
    ):
        if gi in remaining_gold and pi in remaining_pred:
            pairs.append((gi, pi, "boundary_error"))
            remaining_gold.remove(gi)
            remaining_pred.remove(pi)

    sentence_errors = []

    for gi, pi, category in pairs:
        counts[category] += 1

        sentence_errors.append({
            "category": category,
            "gold": entity_info(gold[gi], tokens),
            "predicted": entity_info(pred[pi], tokens)
        })

    for gi in sorted(remaining_gold):
        counts["missed"] += 1

        sentence_errors.append({
            "category": "missed",
            "gold": entity_info(gold[gi], tokens),
            "predicted": None
        })

    for pi in sorted(remaining_pred):
        counts["spurious"] += 1

        sentence_errors.append({
            "category": "spurious",
            "gold": None,
            "predicted": entity_info(pred[pi], tokens)
        })

    if sentence_errors:
        classified_errors.append({
            "id": record["id"],
            "sentence": " ".join(tokens),
            "errors": sentence_errors
        })

summary = {
    "method": "greedy_span_matching",
    "counts": dict(counts),
    "sentences_with_errors": len(classified_errors)
}

with open(
    results_dir / "test_error_taxonomy.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(summary, file, ensure_ascii=False, indent=2)

with open(
    results_dir / "test_classified_errors.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(
        classified_errors,
        file,
        ensure_ascii=False,
        indent=2
    )

print(f"Correct: {counts['correct']}")
print(f"Type errors: {counts['type_error']}")
print(f"Boundary errors: {counts['boundary_error']}")
print(f"Missed: {counts['missed']}")
print(f"Spurious: {counts['spurious']}")
print(f"Sentences with errors: {len(classified_errors)}")

# Reconstruct original exact-match error totals
assert (
    counts["correct"]
    + counts["type_error"]
    + counts["boundary_error"]
    + counts["missed"]
    == 1579
)

assert (
    counts["correct"]
    + counts["type_error"]
    + counts["boundary_error"]
    + counts["spurious"]
    == 1517
)

print("CRF error classification: PASS")
