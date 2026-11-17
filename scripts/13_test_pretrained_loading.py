
import gc

import torch
from transformers import AutoModelForTokenClassification

# Model checkpoints
models = {
    "XLM-RoBERTa": "FacebookAI/xlm-roberta-base",
    "mDeBERTa": "microsoft/mdeberta-v3-base",
    "SEA-LION ModernBERT": "aisingapore/SEA-LION-ModernBERT-300M"
}

# NER labels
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

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Device: {device}")

if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# Test pretrained loading for each model
for model_name, checkpoint in models.items():

    print(f"\nMODEL: {model_name}")
    print(f"Checkpoint: {checkpoint}")

    try:
        model = AutoModelForTokenClassification.from_pretrained(
            checkpoint,
            num_labels=len(label_names),
            id2label=id2label,
            label2id=label2id
        )

        print(f"Architecture: {model.config.model_type}")
        print(f"Number of labels: {model.config.num_labels}")
        print(f"Device: {next(model.parameters()).device}")

        total_params = sum(
            parameter.numel()
            for parameter in model.parameters()
        )

        print(f"Total parameters: {total_params:,}")
        print("Pretrained model loading: PASS")

        del model
        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    except Exception as error:
        print("Pretrained model loading: FAILED")
        print(f"Error type: {type(error).__name__}")
        print(str(error))

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
