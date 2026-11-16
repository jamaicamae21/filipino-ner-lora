
import gc

import torch
from transformers import AutoConfig, AutoModelForTokenClassification

models = {
    "XLM-RoBERTa": "FacebookAI/xlm-roberta-base",
    "mDeBERTa": "microsoft/mdeberta-v3-base",
    "SEA-LION ModernBERT": "aisingapore/SEA-LION-ModernBERT-300M"
}

# Inspect each architecture without loading pretrained weights
for model_name, checkpoint in models.items():
    print(f"\nMODEL: {model_name}")

    try:
        config = AutoConfig.from_pretrained(
            checkpoint,
            num_labels=7
        )

        print(f"Architecture: {config.model_type}")

        with torch.device("meta"):
            model = AutoModelForTokenClassification.from_config(
                config
            )

        # Identify linear layers potentially suitable for LoRA
        attention_layers = set()

        for name, module in model.named_modules():
            if isinstance(module, torch.nn.Linear):
                if any(
                    keyword in name.lower()
                    for keyword in [
                        "attention",
                        "attn",
                        "query",
                        "key",
                        "value"
                    ]
                ):
                    attention_layers.add(name)

        print("Attention-related linear modules:")

        for name in sorted(attention_layers)[:25]:
            print(f"  {name}")

        print(
            f"Total attention-related linear modules: "
            f"{len(attention_layers)}"
        )

        del model
        gc.collect()

    except Exception as error:
        print(f"Inspection failed: {type(error).__name__}")
        print(str(error))
