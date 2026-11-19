
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from datasets import load_from_disk
from datasets.features import features
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
)
from peft import LoraConfig, TaskType, get_peft_model

# Make repository imports available when invoked by file path.
if not __package__:
    sys.path.insert(0, str(next(
        parent for parent in Path(__file__).resolve().parents
        if (parent / "src" / "project_paths.py").is_file()
    )))

from src.project_paths import ROOT

from src.utils import (
    LABELS,
    LABEL2ID,
    ID2LABEL,
    set_random_seed,
    create_data_collator,
    compute_entity_metrics,
)


# ============================================================
# CONFIGURATION
# ============================================================

def load_config():
    config_path = ROOT / "configs" / "final_config.json"

    with open(config_path, "r", encoding="utf-8") as file:
        return json.load(file)


# ============================================================
# MODEL INITIALIZATION
# ============================================================

def initialize_model(model_config, lora_config):
    model_name = model_config["model_name"]

    print(f"\nLoading tokenizer: {model_name}")

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        use_fast=True,
    )

    print(f"Loading pretrained model: {model_name}")

    model = AutoModelForTokenClassification.from_pretrained(
        model_name,
        num_labels=len(LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    peft_config = LoraConfig(
        task_type=TaskType.TOKEN_CLS,
        r=lora_config["r"],
        lora_alpha=lora_config["alpha"],
        lora_dropout=lora_config["dropout"],
        bias=lora_config["bias"],
        target_modules=model_config["target_modules"],
        modules_to_save=["classifier"],
    )

    model = get_peft_model(model, peft_config)

    # Enable gradient checkpointing to help manage GPU memory.
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    model.print_trainable_parameters()

    return model, tokenizer


# ============================================================
# DATA LOADING
# ============================================================

def load_datasets(dataset_path):
    # Compatibility with legacy List metadata.
    features._FEATURE_TYPES["List"] = features.Sequence

    dataset = load_from_disk(str(dataset_path))

    return (
        dataset["train"],
        dataset["validation"],
    )


# ============================================================
# EVALUATION
# ============================================================

def evaluate_model(model, dataloader, device):
    model.eval()

    all_predictions = []
    all_references = []
    total_loss = 0.0
    total_valid_tokens = 0

    with torch.no_grad():
        for batch in dataloader:

            batch = {
                key: value.to(device)
                for key, value in batch.items()
            }

            outputs = model(**batch)

            valid_tokens = (batch["labels"] != -100).sum().item()

            total_loss += outputs.loss.item() * valid_tokens
            total_valid_tokens += valid_tokens

            predictions = torch.argmax(
                outputs.logits,
                dim=-1,
            )

            all_predictions.extend(
                predictions.cpu().tolist()
            )

            all_references.extend(
                batch["labels"].cpu().tolist()
            )

    metrics = compute_entity_metrics(
        all_predictions,
        all_references,
        ID2LABEL,
    )

    metrics["validation_loss"] = (
        total_loss / total_valid_tokens
        if total_valid_tokens > 0
        else 0.0
    )
    return metrics


# ============================================================
# TRAINING
# ============================================================

def train(args):
    config = load_config()

    if args.model not in config["models"]:
        raise ValueError(
            f"Unknown model: {args.model}. "
            f"Available models: {list(config['models'].keys())}"
        )

    seed = args.seed if args.seed is not None else config["seed"]

    if seed not in config["seeds"]:
        raise ValueError(
            f"Invalid seed: {seed}. "
            f"Allowed seeds: {config['seeds']}"
        )

    set_random_seed(seed)

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU not detected. Please check your PyTorch installation."
        )

    device = torch.device("cuda")

    print("\nDevice:", device)
    print("GPU:", torch.cuda.get_device_name(0))

    model_config = config["models"][args.model]

    dataset_path = ROOT / model_config["dataset_path"]

    train_dataset, validation_dataset = load_datasets(
        dataset_path
    )

    print("\nTraining examples:", len(train_dataset))
    print("Validation examples:", len(validation_dataset))

    model, tokenizer = initialize_model(
        model_config,
        config["lora"],
    )

    model.to(device)

    collator = create_data_collator(tokenizer)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        collate_fn=collator,
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=config["batch_size"],
        shuffle=False,
        collate_fn=collator,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )

    max_epochs = args.epochs or config["max_epochs"]
    accumulation_steps = config["gradient_accumulation_steps"]

    output_dir = (
        ROOT
        / "results"
        / "checkpoints"
        / "final"
        / args.model
        / f"seed_{seed}"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    log_dir = ROOT / "results" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    log_path = log_dir / f"final_{args.model}_seed_{seed}.csv"

    best_f1 = -1.0
    early_stopping_best_f1 = -1.0
    epochs_without_improvement = 0

    early_stopping_config = config["early_stopping"]
    early_stopping_enabled = early_stopping_config["enabled"]
    early_stopping_patience = early_stopping_config["patience"]
    early_stopping_min_delta = early_stopping_config["min_delta"]

    global_step = 0
    history = []
    run_peak_gpu_memory = 0.0

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    print("\nStarting training...")
    print("Maximum epochs:", max_epochs)
    print("Batch size:", config["batch_size"])
    print("Gradient accumulation:", accumulation_steps)
    print("Effective batch size:", config["batch_size"] * accumulation_steps)

    training_start = time.time()

    for epoch in range(max_epochs):
        torch.cuda.reset_peak_memory_stats()

        epoch_start = time.time()
        model.train()

        optimizer.zero_grad(set_to_none=True)

        total_train_loss = 0.0
        total_train_tokens = 0
        
        for batch_index, batch in enumerate(train_loader):

            batch = {
                key: value.to(device)
                for key, value in batch.items()
            }

            outputs = model(**batch)

            loss = outputs.loss

            valid_tokens = (batch["labels"] != -100).sum().item()

            total_train_loss += loss.item() * valid_tokens
            total_train_tokens += valid_tokens


            # Determine the number of batches in the current
            # gradient accumulation group.
            group_start = (
                batch_index // accumulation_steps
            ) * accumulation_steps

            group_size = min(
                accumulation_steps,
                len(train_loader) - group_start
            )

            (loss / group_size).backward()

            should_update = (
                (batch_index + 1) % accumulation_steps == 0
                or (batch_index + 1) == len(train_loader)
            )

            if should_update:

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    config["max_grad_norm"],
                )

                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

                global_step += 1

            if args.max_steps and global_step >= args.max_steps:
                break

        average_train_loss = (
            total_train_loss / total_train_tokens
            if total_train_tokens > 0
            else 0.0
        )

        validation_metrics = evaluate_model(
            model,
            validation_loader,
            device,
        )

        epoch_time = time.time() - epoch_start

        # Peak allocated GPU memory during this epoch (training + validation).
        epoch_peak_gpu_memory = (
            torch.cuda.max_memory_allocated() / (1024 ** 3)
        )

        # Highest epoch peak observed so far in this run.
        run_peak_gpu_memory = max(
            run_peak_gpu_memory,
            epoch_peak_gpu_memory,
        )

        result = {
            "epoch": epoch + 1,
            "train_loss": average_train_loss,
            "validation_loss": validation_metrics["validation_loss"],

            # Overall entity-level metrics
            "precision": validation_metrics["precision"],
            "recall": validation_metrics["recall"],
            "f1": validation_metrics["f1"],

            # PER metrics
            "per_precision": validation_metrics["per_entity"]["PER"]["precision"],
            "per_recall": validation_metrics["per_entity"]["PER"]["recall"],
            "per_f1": validation_metrics["per_entity"]["PER"]["f1"],

            # ORG metrics
            "org_precision": validation_metrics["per_entity"]["ORG"]["precision"],
            "org_recall": validation_metrics["per_entity"]["ORG"]["recall"],
            "org_f1": validation_metrics["per_entity"]["ORG"]["f1"],

            # LOC metrics
            "loc_precision": validation_metrics["per_entity"]["LOC"]["precision"],
            "loc_recall": validation_metrics["per_entity"]["LOC"]["recall"],
            "loc_f1": validation_metrics["per_entity"]["LOC"]["f1"],

            # Efficiency metrics
            "training_time_seconds": epoch_time,
            "epoch_peak_gpu_memory_gb": epoch_peak_gpu_memory,
            "peak_gpu_memory_gb": run_peak_gpu_memory,
        }

        history.append(result)

        print("\n" + "=" * 55)
        print(f"Epoch {epoch + 1}/{max_epochs}")
        print(f"Training loss: {average_train_loss:.4f}")
        print(f"Validation loss: {result['validation_loss']:.4f}")
        print(f"Entity Precision: {result['precision']:.4f}")
        print(f"Entity Recall: {result['recall']:.4f}")
        print(f"Entity F1: {result['f1']:.4f}")
        print(f"Epoch time: {epoch_time:.2f} seconds")
        print(f"Epoch peak GPU memory: {epoch_peak_gpu_memory:.2f} GB")
        print(f"Run peak GPU memory so far: {run_peak_gpu_memory:.2f} GB")

# Save checkpoint whenever a new best validation F1 is achieved
        if result["f1"] > best_f1:
            best_f1 = result["f1"]

            best_checkpoint_dir = output_dir / "best"
            best_checkpoint_dir.mkdir(parents=True, exist_ok=True)

            model.save_pretrained(best_checkpoint_dir)
            tokenizer.save_pretrained(best_checkpoint_dir)

            print(f"New best checkpoint saved! F1: {best_f1:.4f}")

        
        # Early stopping: require improvement of at least min_delta
        if early_stopping_best_f1 < 0:
            early_stopping_improvement = None
        else:
            early_stopping_improvement = (
                result["f1"] - early_stopping_best_f1
            )

        if (
            early_stopping_improvement is None
            or early_stopping_improvement >= early_stopping_min_delta
        ):
            previous_best_f1 = early_stopping_best_f1
            early_stopping_best_f1 = result["f1"]
            epochs_without_improvement = 0

            if previous_best_f1 < 0:
                print(
                    "Initial validation F1 established: "
                    f"{result['f1']:.4f}"
                )
            else:
                print(
                    "Qualifying improvement: "
                    f"+{early_stopping_improvement:.4f}"
                )
        else:
            epochs_without_improvement += 1

            print(
                f"No qualifying improvement: "
                f"{epochs_without_improvement}/"
                f"{early_stopping_patience} epochs"
            )


        # Save the log after every epoch, including the epoch that triggers early stopping.
        with open(log_path, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=list(history[0].keys()),
            )
            writer.writeheader()
            writer.writerows(history)

        if (
            early_stopping_enabled
            and epochs_without_improvement >= early_stopping_patience
        ):
            print("Early stopping triggered.")
            print(f"Best validation F1: {best_f1:.4f}")
            break

        if args.max_steps and global_step >= args.max_steps:
            print("\nMaximum diagnostic steps reached.")
            break

    total_training_time = time.time() - training_start

    print("\n" + "=" * 55)
    print("TRAINING COMPLETED")
    print("=" * 55)
    print("Model:", args.model)
    print("Best validation F1:", round(best_f1, 4))
    print("Run peak GPU memory:", round(run_peak_gpu_memory, 3), "GB")
    print("Total training time:", round(total_training_time, 2), "seconds")
    print("Training log:", log_path)
    print("Checkpoint directory:", output_dir)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        type=str,
        default="xlm_roberta",
        choices=[
            "xlm_roberta",
            "mdeberta",
            "sealion_modernbert",
        ],
    )

    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Optional short diagnostic run.",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override maximum epochs for a run.",
    )

    parser.add_argument(
    "--seed",
    type=int,
    default=None,
    help="Random seed for the experiment.",
    )

    args = parser.parse_args()

    train(args)
