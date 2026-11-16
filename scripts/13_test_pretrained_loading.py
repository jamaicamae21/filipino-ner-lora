
import gc

import torch
from transformers import AutoModelForTokenClassification

# Test the first pretrained model
model_name = "FacebookAI/xlm-roberta-base"

label_names = [
    "O",
    "B-PER",
    "I-PER",
    "B-ORG",
    "I-ORG",
    "B-LOC",
    "I-LOC"
]

id2label = {
    i: label
    for i, label in enumerate(label_names)
}

label2id = {
    label: i
    for i, label in enumerate(label_names)
}

print(f"Loading pretrained model: {model_name}")

# Load pretrained encoder and initialize NER classification head
model = AutoModelForTokenClassification.from_pretrained(
    model_name,
    num_labels=len(label_names),
    id2label=id2label,
    label2id=label2id
)

print(f"Model architecture: {model.config.model_type}")
print(f"Number of labels: {model.config.num_labels}")
print(f"Device: {next(model.parameters()).device}")

# Count model parameters
total_params = sum(
    parameter.numel()
    for parameter in model.parameters()
)

print(f"Total parameters: {total_params:,}")
print("Pretrained model loading: PASS")

# Release model memory
del model
gc.collect()
