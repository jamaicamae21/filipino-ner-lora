
import gc
import sys
from pathlib import Path

import torch
from datasets import load_from_disk
from datasets.features import features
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

# Project paths
dataset_path = ROOT / "data" / "processed" / "mdeberta"

model_name = "microsoft/mdeberta-v3-base"

label_names = [
    "O", "B-PER", "I-PER",
    "B-ORG", "I-ORG",
    "B-LOC", "I-LOC"
]

# Check GPU availability
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"Device: {device}")

if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# Compatibility mapping for legacy serialized List features
features._FEATURE_TYPES["List"] = features.Sequence

# Load processed data
dataset = load_from_disk(str(dataset_path))

# Load processed data
dataset = load_from_disk(str(dataset_path))

print("\nDataset loaded successfully!")
print(f"Train examples: {len(dataset['train'])}")

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(
    model_name,
    use_fast=True
)

# Load pretrained model
model = AutoModelForTokenClassification.from_pretrained(
    model_name,
    num_labels=len(label_names),
    id2label=dict(enumerate(label_names)),
    label2id={
        label: i for i, label in enumerate(label_names)
    }
)

# Attach LoRA adapters
lora_config = LoraConfig(
    task_type=TaskType.TOKEN_CLS,
    r=8,
    lora_alpha=16,
    lora_dropout=0.1,
    target_modules=["query_proj", "value_proj"],
    bias="none",
    modules_to_save=["classifier"]
)

model = get_peft_model(model, lora_config)

# Display trainable parameters
model.print_trainable_parameters()

model.to(device)
model.train()

# Prepare one small training batch
collator = DataCollatorForTokenClassification(
    tokenizer=tokenizer,
    padding=True
)

batch = collator([
    dataset["train"][0],
    dataset["train"][1]
])

batch = {
    key: value.to(device)
    for key, value in batch.items()
}

# Use AdamW to update trainable parameters
optimizer = torch.optim.AdamW(
    (p for p in model.parameters() if p.requires_grad),
    lr=2e-4
)

# Save one trainable LoRA parameter before optimization
parameter_name, parameter = next(
    (name, p)
    for name, p in model.named_parameters()
    if p.requires_grad and "lora_B" in name
)

before = parameter.detach().clone()

# Perform one training step
optimizer.zero_grad()

outputs = model(**batch)
loss = outputs.loss

print(f"\nLoss before update: {loss.item():.4f}")

loss.backward()

# Check that gradients exist
gradient_norm = parameter.grad.norm().item()

print(f"Parameter: {parameter_name}")
print(f"Gradient norm: {gradient_norm:.6f}")

assert torch.isfinite(loss).item()
assert gradient_norm > 0

optimizer.step()

# Verify the parameter was updated
difference = (
    parameter.detach() - before
).abs().max().item()

print(f"Maximum parameter change: {difference:.8f}")

assert difference > 0

print("\nmDeBERTa-v3 LoRA backward pass: PASS")

# Release memory
del outputs, batch, optimizer, model
gc.collect()

if torch.cuda.is_available():
    torch.cuda.empty_cache()
