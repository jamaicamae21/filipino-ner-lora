
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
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

# Load the original dataset and tokenizer
dataset = load_dataset("ljvmiranda921/tlunified-ner")

tokenizer = AutoTokenizer.from_pretrained(
    "FacebookAI/xlm-roberta-base",
    use_fast=True
)

# Analyze sequence lengths without truncation
lengths_by_split = {}
batch_size = 256

for split in ["train", "validation", "test"]:
    token_lists = [
        example["tokens"]
        for example in dataset[split]
    ]

    sequence_lengths = []

    # Process sentences in batches
    for start in range(0, len(token_lists), batch_size):
        batch = token_lists[start:start + batch_size]

        encoded = tokenizer(
            batch,
            is_split_into_words=True,
            truncation=False,
            padding=False
        )

        sequence_lengths.extend(
            len(ids) for ids in encoded["input_ids"]
        )

    lengths = np.array(sequence_lengths)

    lengths_by_split[split] = lengths

    print(f"\n{split.upper()} SEQUENCE STATISTICS")
    print(f"Total sequences: {len(lengths)}")
    print(f"Mean: {lengths.mean():.2f}")
    print(f"Median: {np.median(lengths):.2f}")
    print(f"95th percentile: {np.percentile(lengths, 95):.2f}")
    print(f"Maximum: {lengths.max()}")

    for limit in [128, 256]:
        count = np.sum(lengths > limit)
        percentage = count / len(lengths) * 100

        print(
            f"Sequences exceeding {limit}: "
            f"{count} ({percentage:.2f}%)"
        )

# Plot sequence length distributions
fig, ax = plt.subplots(figsize=(10, 6))

for split, lengths in lengths_by_split.items():
    ax.hist(
        lengths,
        bins=40,
        alpha=0.45,
        label=split.capitalize()
    )

ax.axvline(
    128,
    color="red",
    linestyle="--",
    linewidth=2,
    label="128-token limit"
)

ax.axvline(
    256,
    color="green",
    linestyle="--",
    linewidth=2,
    label="256-token limit"
)

ax.set_title("XLM-RoBERTa Sequence Length Distribution")
ax.set_xlabel("Number of Subword Tokens")
ax.set_ylabel("Number of Sequences")
ax.legend()

plt.tight_layout()

# Save visualization
output_path = figure_dir / "xlmr_sequence_lengths.png"

plt.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(f"\nVisualization saved to: {output_path}")
