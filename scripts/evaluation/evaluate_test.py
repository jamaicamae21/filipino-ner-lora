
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
from transformers import AutoTokenizer, AutoModelForTokenClassification
from peft import PeftModel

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
    create_data_collator,
    compute_entity_metrics,
)


def load_config():
    config_path = ROOT / "configs" / "final_config.json"
    with open(config_path, "r", encoding="utf-8") as file:
        return json.load(file)


def load_test_dataset(dataset_path):
    # Compatibility with legacy List metadata.
    features._FEATURE_TYPES["List"] = features.Sequence

    dataset = load_from_disk(str(dataset_path))
    return dataset["test"]


def load_model_and_tokenizer(model_config, checkpoint_path):
    model_name = model_config["model_name"]

    print(f"\nLoading tokenizer: {model_name}")

    tokenizer = AutoTokenizer.from_pretrained(
        str(checkpoint_path),
        use_fast=True,
    )

    print(f"Loading base model: {model_name}")

    base_model = AutoModelForTokenClassification.from_pretrained(
        model_name,
        num_labels=len(LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    print(f"Loading LoRA adapter: {checkpoint_path}")

    model = PeftModel.from_pretrained(
        base_model,
        str(checkpoint_path),
        is_trainable=False,
    )

    return model, tokenizer


def evaluate_model(model, dataloader, device):
    model.eval()

    all_predictions = []
    all_references = []

    total_loss = 0.0
    total_valid_tokens = 0

    start_time = time.time()

    with torch.no_grad():
        for batch_index, batch in enumerate(dataloader, start=1):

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

            all_predictions.extend(predictions.cpu().tolist())
            all_references.extend(batch["labels"].cpu().tolist())

            if batch_index % 20 == 0:
                print(f"  Evaluated batches: {batch_index}/{len(dataloader)}")

    metrics = compute_entity_metrics(
        all_predictions,
        all_references,
        ID2LABEL,
    )

    metrics["test_loss"] = (
        total_loss / total_valid_tokens
        if total_valid_tokens > 0
        else 0.0
    )

    metrics["evaluation_time_seconds"] = time.time() - start_time

    return metrics


def evaluate_run(model_key, seed, config, batch_size):
    model_config = config["models"][model_key]

    checkpoint_path = (
        ROOT
        / "results"
        / "checkpoints"
        / "final"
        / model_key
        / f"seed_{seed}"
        / "best"
    )

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    dataset_path = ROOT / model_config["dataset_path"]
    test_dataset = load_test_dataset(dataset_path)

    print("\n" + "=" * 65)
    print(f"MODEL: {model_key}")
    print(f"SEED: {seed}")
    print(f"TEST EXAMPLES: {len(test_dataset)}")
    print("=" * 65)

    model, tokenizer = load_model_and_tokenizer(
        model_config,
        checkpoint_path,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    collator = create_data_collator(tokenizer)

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collator,
    )

    metrics = evaluate_model(model, test_loader, device)

    result = {
        "model": model_key,
        "seed": seed,
        "test_examples": len(test_dataset),
        "test_loss": metrics["test_loss"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
        "evaluation_time_seconds": metrics["evaluation_time_seconds"],
    }

    for entity_type in ["PER", "ORG", "LOC"]:
        entity_metrics = metrics["per_entity"][entity_type]

        result[f"{entity_type.lower()}_precision"] = entity_metrics["precision"]
        result[f"{entity_type.lower()}_recall"] = entity_metrics["recall"]
        result[f"{entity_type.lower()}_f1"] = entity_metrics["f1"]

    for metric_name in [
        "true_positives",
        "false_positives",
        "false_negatives",
    ]:
        result[metric_name] = metrics[metric_name]

    for entity_type in ["PER", "ORG", "LOC"]:
        for metric_name in [
            "true_positives",
            "false_positives",
            "false_negatives",
        ]:
            result[f"{entity_type.lower()}_{metric_name}"] = (
                metrics["per_entity"][entity_type][metric_name]
            )

    print("\nTEST RESULTS")
    print(f"Precision: {result['precision']:.4f}")
    print(f"Recall:    {result['recall']:.4f}")
    print(f"F1:        {result['f1']:.4f}")
    print(f"Test loss: {result['test_loss']:.4f}")

    for entity_type in ["PER", "ORG", "LOC"]:
        print(
            f"{entity_type} F1: "
            f"{result[f'{entity_type.lower()}_f1']:.4f}"
        )

    del model
    del tokenizer
    del test_loader
    del test_dataset

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return result



def save_run_results(results):
    output_path = ROOT / "results" / "final_test_run_summary.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not results:
        raise ValueError("No evaluation results to save.")

    new_result = results[-1]

    existing_results = []

    if output_path.exists():
        with open(
            output_path,
            "r",
            newline="",
            encoding="utf-8"
        ) as file:
            existing_results = list(csv.DictReader(file))

    # Remove the previous row for this exact model and seed.
    existing_results = [
        row for row in existing_results
        if not (
            row["model"] == new_result["model"]
            and int(row["seed"]) == int(new_result["seed"])
        )
    ]

    # Add the newly evaluated result.
    existing_results.append(new_result)

    # Keep results in a consistent model/seed order.
    model_order = {
        "xlm_roberta": 0,
        "mdeberta": 1,
        "sealion_modernbert": 2,
    }

    existing_results.sort(
        key=lambda row: (
            model_order.get(row["model"], 99),
            int(row["seed"])
        )
    )

    fieldnames = list(new_result.keys())

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )
        writer.writeheader()
        writer.writerows(existing_results)

    print(
        f"\nSaved run-level results: {output_path}"
    )
    print(
        f"Total recorded runs: {len(existing_results)}"
    )



def save_model_summary(results):
    import pandas as pd

    df = pd.DataFrame(results)

    metric_columns = [
        "precision",
        "recall",
        "f1",
        "test_loss",
        "per_precision",
        "per_recall",
        "per_f1",
        "org_precision",
        "org_recall",
        "org_f1",
        "loc_precision",
        "loc_recall",
        "loc_f1",
        "evaluation_time_seconds",
    ]

    summary_rows = []

    for model_key, group in df.groupby("model"):
        row = {
            "model": model_key,
            "number_of_seeds": len(group),
        }

        for metric in metric_columns:
            row[f"{metric}_mean"] = group[metric].mean()
            row[f"{metric}_sd"] = group[metric].std(ddof=1)

        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)

    output_path = ROOT / "results" / "final_test_model_summary.csv"
    summary_df.to_csv(output_path, index=False)

    print(f"Saved model-level results: {output_path}")
    print("\nMODEL-LEVEL TEST RESULTS")
    print(summary_df[["model", "f1_mean", "f1_sd"]].to_string(index=False))


def main():
    parser = argparse.ArgumentParser(
        description="Final test evaluation for Filipino NER encoders."
    )

    parser.add_argument(
        "--model",
        choices=["xlm_roberta", "mdeberta", "sealion_modernbert"],
        default=None,
    )

    parser.add_argument(
        "--seed",
        type=int,
        choices=[42, 123, 456],
        default=None,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
    )

    args = parser.parse_args()

    config = load_config()

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU not detected. Please check your PyTorch installation."
        )

    print("GPU:", torch.cuda.get_device_name(0))

    models = [args.model] if args.model else list(config["models"].keys())
    seeds = [args.seed] if args.seed is not None else config["seeds"]

    results = []

    for model_key in models:
        for seed in seeds:
            result = evaluate_run(
                model_key,
                seed,
                config,
                args.batch_size,
            )
            results.append(result)

            # Save after every successful run.
            save_run_results(results)

    if len(results) == 9:
        save_model_summary(results)

    print("\nTEST EVALUATION COMPLETED.")
    print("Successful evaluations:", len(results))


if __name__ == "__main__":
    main()
