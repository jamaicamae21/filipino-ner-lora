
import gc

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoConfig, AutoModelForTokenClassification

# Model checkpoints and architecture-specific LoRA targets
models = {
    "XLM-RoBERTa": {
        "checkpoint": "FacebookAI/xlm-roberta-base",
        "target_modules": ["query", "value"]
    },
    "mDeBERTa": {
        "checkpoint": "microsoft/mdeberta-v3-base",
        "target_modules": ["query_proj", "value_proj"]
    },
    "SEA-LION ModernBERT": {
        "checkpoint": "aisingapore/SEA-LION-ModernBERT-300M",
        "target_modules": ["Wqkv"]
    }
}

# Test adapter initialization for each model
for model_name, settings in models.items():
    print(f"\nMODEL: {model_name}")

    try:
        config = AutoConfig.from_pretrained(
            settings["checkpoint"],
            num_labels=7
        )

        with torch.device("meta"):
            model = AutoModelForTokenClassification.from_config(
                config
            )

        # Configure LoRA for token classification
        lora_config = LoraConfig(
            task_type=TaskType.TOKEN_CLS,
            r=8,
            lora_alpha=16,
            lora_dropout=0.1,
            target_modules=settings["target_modules"],
            bias="none",
            modules_to_save=["classifier"]
        )

        # Attach LoRA adapters
        lora_model = get_peft_model(
            model,
            lora_config
        )

        # Count LoRA adapter modules
        adapter_count = sum(
            1
            for name, module in lora_model.named_modules()
            if "lora_A" in name
            and isinstance(module, torch.nn.ModuleDict)
        )

        print(f"Target modules: {settings['target_modules']}")
        print(f"LoRA adapter locations: {adapter_count}")

        lora_model.print_trainable_parameters()

        print("LoRA initialization: PASS")

        del lora_model
        del model
        gc.collect()

    except Exception as error:
        print(f"LoRA initialization: FAILED")
        print(f"Error type: {type(error).__name__}")
        print(str(error))
