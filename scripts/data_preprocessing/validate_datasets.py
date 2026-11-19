
import sys
from pathlib import Path
from collections import Counter

from datasets import load_from_disk

from datasets.features import features

# Make repository imports available when invoked by file path.
if not __package__:
    sys.path.insert(0, str(next(
        parent for parent in Path(__file__).resolve().parents
        if (parent / "src" / "project_paths.py").is_file()
    )))

from src.project_paths import ROOT

# Compatibility mapping for legacy serialized List features
features._FEATURE_TYPES["List"] = features.Sequence

# Set project paths
processed_dir = ROOT / "data" / "processed"

model_folders = {
    "XLM-RoBERTa": "xlm_roberta",
    "mDeBERTa": "mdeberta",
    "SEA-LION ModernBERT": "sealion_modernbert"
}

expected_sizes = {
    "train": 6252,
    "validation": 782,
    "test": 782
}

num_labels = 7
max_length = 256

# Validate each model's saved dataset
for model_name, folder in model_folders.items():
    dataset_path = processed_dir / folder
    dataset = load_from_disk(str(dataset_path))

    print(f"\nMODEL: {model_name}")

    for split, expected_size in expected_sizes.items():
        split_data = dataset[split]

        assert len(split_data) == expected_size, (
            f"Unexpected number of examples in {split}"
        )

        label_counts = Counter()
        longest_sequence = 0

        for example in split_data:
            input_ids = example["input_ids"]
            labels = example["labels"]
            attention_mask = example["attention_mask"]

            assert len(input_ids) == len(labels)
            assert len(input_ids) == len(attention_mask)
            assert len(input_ids) <= max_length

            assert all(
                label == -100 or 0 <= label < num_labels
                for label in labels
            )

            longest_sequence = max(
                longest_sequence,
                len(input_ids)
            )

            label_counts.update(
                label for label in labels if label != -100
            )

        print(f"\n{split.capitalize()}")
        print(f"Examples: {len(split_data)}")
        print(f"Maximum saved length: {longest_sequence}")
        print(f"Labeled tokens: {sum(label_counts.values())}")
        print(f"Ignored tokens: not counted")
        print("Validation: PASS")

print("\nAll processed datasets passed validation.")
