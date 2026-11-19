
import gc
import sys
from pathlib import Path

import torch
from datasets import load_from_disk
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification
)

# Make repository imports available when invoked by file path.
if not __package__:
    sys.path.insert(0, str(next(
        parent for parent in Path(__file__).resolve().parents
        if (parent / "src" / "project_paths.py").is_file()
    )))

from src.project_paths import ROOT

dataset_path = ROOT / "data" / "processed" / "xlm_roberta"

model_name = "FacebookAI/xlm-roberta-base"

label_names = [
    "O", "B-PER", "I-PER",
    "B-ORG", "I-ORG",
    "B-LOC", "I-LOC"
]

# Load the processed Filipino NER dataset
dataset = load_from_disk(str(dataset_path))

# Load the tokenizer and pretrained model
tokenizer = AutoTokenizer.from_pretrained(
    model_name,
    use_fast=True
)

model = AutoModelForTokenClassification.from_pretrained(
    model_name,
    num_labels=len(label_names),
    id2label=dict(enumerate(label_names)),
    label2id={
        label: i for i, label in enumerate(label_names)
    }
)

# Configure LoRA for XLM-RoBERTa attention layers
lora_config = LoraConfig(
    task_type=TaskType.TOKEN_CLS,
    r=8,
    lora_alpha=16,
    lora_dropout=0.1,
    target_modules=["query", "value"],
    bias="none",
    modules_to_save=["classifier"]
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# Dynamically pad two training examples
collator = DataCollatorForTokenClassification(
    tokenizer=tokenizer,
    padding=True
)

examples = [
    dataset["train"][0],
    dataset["train"][1]
]

batch = collator(examples)

print(f"Input shape: {tuple(batch['input_ids'].shape)}")
print(f"Label shape: {tuple(batch['labels'].shape)}")

# Test inference and loss computation
model.eval()

with torch.no_grad():
    outputs = model(**batch)

print(f"Logits shape: {tuple(outputs.logits.shape)}")
print(f"Loss: {outputs.loss.item():.4f}")

assert outputs.logits.shape[-1] == 7
assert torch.isfinite(outputs.loss).item()

print("XLM-RoBERTa LoRA forward pass: PASS")

del outputs, batch, model
gc.collect()
