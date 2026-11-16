
from datasets import load_dataset
from collections import Counter

# Load the official TLUnified-NER dataset
dataset = load_dataset("ljvmiranda921/tlunified-ner")

# Inspect the available dataset splits
print("Dataset splits:")
print(dataset)

# Inspect the number of examples per split
for split, data in dataset.items():
    print(f"{split}: {len(data)} examples")

# Inspect the dataset features
print("\nDataset features:")
print(dataset["train"].features)

# Inspect one training example
sample = dataset["train"][0]

print("\nSample tokens:")
print(sample["tokens"])

print("\nSample NER tags:")
print(sample["ner_tags"])


# Retrieve the label names
label_names = dataset["train"].features["ner_tags"].feature.names

# Count BIO labels across each dataset split
for split in ["train", "validation", "test"]:
    label_counts = Counter()

    for example in dataset[split]:
        label_counts.update(example["ner_tags"])

    total_tokens = sum(label_counts.values())

    print(f"\n{split.upper()} LABEL DISTRIBUTION")
    print(f"Total tokens: {total_tokens}")

    for label_id, label_name in enumerate(label_names):
        count = label_counts[label_id]
        percentage = count / total_tokens * 100

        print(f"{label_name}: {count} ({percentage:.2f}%)")

