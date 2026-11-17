
from collections import Counter

from datasets import load_dataset

dataset = load_dataset("ljvmiranda921/tlunified-ner")

print("Dataset splits:")
for split_name, split in dataset.items():
    print(f"{split_name}: {len(split)} examples")

train = dataset["train"]

print("\nDataset columns:")
print(train.column_names)

print("\nDataset features:")
print(train.features)

print("\nFirst example:")
example = train[0]

for key, value in example.items():
    print(f"{key}: {value}")

# Inspect label distribution if labels are stored as integers
for column in train.column_names:
    feature = train.features[column]

    if hasattr(feature, "feature") and hasattr(
        feature.feature, "names"
    ):
        label_names = feature.feature.names
        counts = Counter()

        for labels in train[column]:
            counts.update(labels)

        print(f"\nLabel distribution for '{column}':")
        for label_id, count in sorted(counts.items()):
            print(f"{label_names[label_id]}: {count}")
