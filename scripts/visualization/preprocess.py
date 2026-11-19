
from datasets import load_dataset
from transformers import AutoTokenizer
import sys
from pathlib import Path

import matplotlib.pyplot as plt

# Make repository imports available when invoked by file path.
if not __package__:
    sys.path.insert(0, str(next(
        parent for parent in Path(__file__).resolve().parents
        if (parent / "src" / "project_paths.py").is_file()
    )))

from src.project_paths import ROOT

# Load dataset and tokenizer
dataset = load_dataset("ljvmiranda921/tlunified-ner")

model_name = "FacebookAI/xlm-roberta-base"
tokenizer = AutoTokenizer.from_pretrained(
    model_name,
    use_fast=True
)

# Retrieve BIO label names
label_names = dataset["train"].features["ner_tags"].feature.names

# Select one training example
sample = dataset["train"][0]

# Tokenize the original words
encoded = tokenizer(
    sample["tokens"],
    is_split_into_words=True,
    truncation=True,
    max_length=128
)

word_ids = encoded.word_ids()
aligned_labels = []
previous_word_id = None

# Align BIO labels with the first subtoken of each word
for word_id in word_ids:
    if word_id is None:
        aligned_labels.append(-100)
    elif word_id != previous_word_id:
        aligned_labels.append(sample["ner_tags"][word_id])
    else:
        aligned_labels.append(-100)

    previous_word_id = word_id

# Convert token IDs to readable tokens
tokens = tokenizer.convert_ids_to_tokens(
    encoded["input_ids"]
)

# Display the aligned labels
print(f"{'TOKEN':20} {'WORD ID':10} {'NER LABEL'}")

for token, word_id, label_id in zip(
    tokens, word_ids, aligned_labels
):
    label = (
        label_names[label_id]
        if label_id != -100
        else "IGNORED"
    )

    print(f"{token:20} {str(word_id):10} {label}")

# Verify that every token has a corresponding label
assert len(encoded["input_ids"]) == len(aligned_labels)

print("\nBIO label alignment successful!")



# Select words to visualize
selected_words = ["MMDA", "Fernando", "pinipigil", "mahahalagang"]

# Collect the corresponding subwords and aligned labels
rows = []

for word in selected_words:
    word_index = sample["tokens"].index(word)

    for token, word_id, label_id in zip(
        tokens, word_ids, aligned_labels
    ):
        if word_id == word_index:
            label = (
                label_names[label_id]
                if label_id != -100
                else "IGNORED"
            )
            rows.append((word, token, label))

# Create a visualization of subword alignment
fig, ax = plt.subplots(figsize=(10, max(3, len(rows) * 0.55)))

colors = {
    "B-PER": "#b7e4c7",
    "B-ORG": "#a9d6e5",
    "O": "#e2e8f0",
    "IGNORED": "#f8fafc"
}

for i, (word, token, label) in enumerate(rows):
    ax.barh(
        i,
        1,
        color=colors.get(label, "#e2e8f0"),
        edgecolor="#64748b",
        height=0.75
    )

    ax.text(0.05, i, f"{token}  ({label})", va="center", fontsize=10)

ax.set_yticks(range(len(rows)))
ax.set_yticklabels([row[0] for row in rows])
ax.invert_yaxis()
ax.set_xlim(0, 1)
ax.set_xticks([])
ax.set_ylabel("Original word")
ax.set_title("XLM-RoBERTa Subword and BIO Label Alignment")

for spine in ax.spines.values():
    spine.set_visible(False)

# Save the figure in the project results directory
output_dir = ROOT / "results" / "figures"
output_dir.mkdir(parents=True, exist_ok=True)

output_path = output_dir / "xlmr_token_alignment.png"

plt.tight_layout()
plt.savefig(output_path, dpi=300, bbox_inches="tight")
plt.close()

print(f"\nVisualization saved to: {output_path}")
