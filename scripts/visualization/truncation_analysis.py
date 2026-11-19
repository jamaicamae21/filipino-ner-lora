
from collections import Counter

import matplotlib.pyplot as plt
import sys
from pathlib import Path
from datasets import load_dataset
from transformers import AutoTokenizer

# Make repository imports available when invoked by file path.
if not __package__:
    sys.path.insert(0, str(next(
        parent for parent in Path(__file__).resolve().parents
        if (parent / "src" / "project_paths.py").is_file()
    )))

from src.project_paths import ROOT

# Set project paths
figure_dir = ROOT / "results" / "figures"
figure_dir.mkdir(parents=True, exist_ok=True)

# Load dataset and tokenizer
dataset = load_dataset("ljvmiranda921/tlunified-ner")

tokenizer = AutoTokenizer.from_pretrained(
    "FacebookAI/xlm-roberta-base",
    use_fast=True
)

label_names = dataset["train"].features["ner_tags"].feature.names

results = {}

# Compare both maximum sequence lengths
for max_length in [128, 256]:
    results[max_length] = {}

    for split in ["train", "validation", "test"]:
        removed_labels = Counter()
        affected_sentences = 0
        removed_words = 0

        for example in dataset[split]:
            encoded = tokenizer(
                example["tokens"],
                is_split_into_words=True,
                truncation=True,
                max_length=max_length
            )

            retained_word_ids = {
                word_id
                for word_id in encoded.word_ids()
                if word_id is not None
            }

            missing_word_ids = (
                set(range(len(example["tokens"])))
                - retained_word_ids
            )

            if missing_word_ids:
                affected_sentences += 1

            removed_words += len(missing_word_ids)

            for word_id in missing_word_ids:
                label_id = example["ner_tags"][word_id]
                removed_labels[label_names[label_id]] += 1

        entity_labels = [
            "B-PER", "I-PER",
            "B-ORG", "I-ORG",
            "B-LOC", "I-LOC"
        ]

        removed_entities = sum(
            removed_labels[label]
            for label in entity_labels
        )

        results[max_length][split] = removed_entities

        print(f"\n{split.upper()} - MAX LENGTH {max_length}")
        print(f"Affected sentences: {affected_sentences}")
        print(f"Removed original words: {removed_words}")
        print(f"Removed entity-labeled words: {removed_entities}")

# Visualize the comparison
splits = ["train", "validation", "test"]

counts_128 = [results[128][split] for split in splits]
counts_256 = [results[256][split] for split in splits]

fig, ax = plt.subplots(figsize=(9, 5))

x = range(len(splits))
width = 0.35

ax.bar(
    [i - width / 2 for i in x],
    counts_128,
    width,
    label="128 tokens"
)

ax.bar(
    [i + width / 2 for i in x],
    counts_256,
    width,
    label="256 tokens"
)

ax.set_xticks(list(x))
ax.set_xticklabels([split.capitalize() for split in splits])

ax.set_ylabel("Removed Entity-Labeled Words")
ax.set_title("Truncation Impact: 128 vs. 256 Tokens")
ax.legend()

plt.tight_layout()

output_path = figure_dir / "xlmr_truncation_comparison.png"

plt.savefig(output_path, dpi=300, bbox_inches="tight")
plt.close()

print(f"\nVisualization saved to: {output_path}")
