
import sys
from pathlib import Path

from datasets import load_dataset
from datasets.features import features
from transformers import AutoTokenizer

# Make repository imports available when invoked by file path.
if not __package__:
    sys.path.insert(0, str(next(
        parent for parent in Path(__file__).resolve().parents
        if (parent / "src" / "project_paths.py").is_file()
    )))

from src.project_paths import ROOT

# Compatibility fix for legacy List feature metadata
features._FEATURE_TYPES["List"] = features.Sequence

# Set project paths
output_dir = ROOT / "data" / "processed" / "sealion_modernbert"

# Load dataset and tokenizer
dataset = load_dataset("ljvmiranda921/tlunified-ner")

model_name = "aisingapore/SEA-LION-ModernBERT-300M"

tokenizer = AutoTokenizer.from_pretrained(
    model_name,
    use_fast=True
)

label_names = dataset["train"].features["ner_tags"].feature.names

# Tokenize sentences and align BIO labels
def tokenize_and_align_labels(examples):
    tokenized = tokenizer(
        examples["tokens"],
        is_split_into_words=True,
        truncation=True,
        max_length=256
    )

    all_labels = []

    for i, original_labels in enumerate(examples["ner_tags"]):
        word_ids = tokenized.word_ids(batch_index=i)
        previous_word_id = None
        aligned_labels = []

        for word_id in word_ids:
            if word_id is None:
                aligned_labels.append(-100)
            elif word_id != previous_word_id:
                aligned_labels.append(original_labels[word_id])
            else:
                aligned_labels.append(-100)

            previous_word_id = word_id

        all_labels.append(aligned_labels)

    tokenized["labels"] = all_labels
    return tokenized


# Process all dataset splits
tokenized_dataset = dataset.map(
    tokenize_and_align_labels,
    batched=True,
    remove_columns=dataset["train"].column_names,
    desc="Tokenizing SEA-LION dataset"
)

# Verify token and label alignment
for split in tokenized_dataset:
    for example in tokenized_dataset[split]:
        assert len(example["input_ids"]) == len(example["labels"])
        assert len(example["input_ids"]) <= 256

# Save processed dataset
output_dir.mkdir(parents=True, exist_ok=True)

tokenized_dataset.save_to_disk(str(output_dir))

print("\nSEA-LION preprocessing completed!")

for split in tokenized_dataset:
    print(f"{split}: {len(tokenized_dataset[split])} examples")

print(f"\nSaved to: {output_dir}")
print(f"BIO labels: {label_names}")
