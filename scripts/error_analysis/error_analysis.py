
import csv
import json
import sys
from pathlib import Path

import torch
from datasets import load_dataset, load_from_disk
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

from src.utils import LABELS, LABEL2ID, ID2LABEL
from src.utils import compute_entity_metrics

# --------------------------------------------------
# Configuration
# --------------------------------------------------

SEEDS = [42, 123, 456]

MODEL_NAMES = {
    "xlm_roberta": "XLM-RoBERTa",
    "mdeberta": "mDeBERTa",
    "sealion_modernbert": "SEA-LION ModernBERT",
}

OUTPUT_DIR = ROOT / "results" / "error_analysis"

# Compatibility with legacy dataset metadata
features._FEATURE_TYPES["List"] = features.Sequence


def load_config():
    with open(ROOT / "configs" / "final_config.json", encoding="utf-8") as f:
        return json.load(f)



def load_expected_test_metrics(model_key, seed):
    """Load recorded test metrics for a specific model and seed."""

    results_path = ROOT / "results" / "final_test_run_summary.csv"

    with open(results_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)

        for row in reader:
            if (
                row["model"] == model_key
                and int(row["seed"]) == seed
            ):
                return {
                    "precision": float(row["precision"]),
                    "recall": float(row["recall"]),
                    "f1": float(row["f1"]),
                }

    raise ValueError(
        f"No recorded test metrics found for {model_key}, seed {seed}"
    )

def extract_entities(labels):
    """Extract strict BIO entity spans using word positions."""
    entities = []
    current_type = None
    start = None

    def close_entity(end):
        if current_type is not None:
            entities.append({
                "type": current_type,
                "start": start,
                "end": end,
            })

    for index, label in enumerate(labels):
        if label.startswith("B-"):
            close_entity(index)
            current_type = label[2:]
            start = index

        elif label.startswith("I-"):
            entity_type = label[2:]

            if current_type != entity_type:
                close_entity(index)
                current_type = entity_type
                start = index

        else:
            close_entity(index)
            current_type = None
            start = None

    close_entity(len(labels))
    return entities


def classify_entity_errors(gold_entities, pred_entities):
    """
    Compare exact (type, start, end) spans.
    Return exact matches, false positives, and false negatives.
    """
    gold_set = {
        (e["type"], e["start"], e["end"])
        for e in gold_entities
    }

    pred_set = {
        (e["type"], e["start"], e["end"])
        for e in pred_entities
    }

    correct = gold_set & pred_set
    false_positive = pred_set - gold_set
    false_negative = gold_set - pred_set

    return correct, false_positive, false_negative


def write_csv(path, rows):
    if not rows:
        print(f"No rows to save: {path.name}")
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved: {path}")


def load_original_test():
    dataset = load_dataset("ljvmiranda921/tlunified-ner")
    return dataset["test"]


def reconstruct_and_verify(original_test, processed_test, tokenizer):
    """
    Recreate tokenization and label alignment.
    Verify exact equality against saved processed test inputs.
    """
    reconstructed = []

    for example_index, example in enumerate(original_test):
        encoded = tokenizer(
            example["tokens"],
            is_split_into_words=True,
            truncation=True,
            max_length=256,
        )

        word_ids = encoded.word_ids()
        aligned_labels = []
        previous_word_id = None

        for word_id in word_ids:
            if word_id is None:
                aligned_labels.append(-100)
            elif word_id != previous_word_id:
                aligned_labels.append(example["ner_tags"][word_id])
            else:
                aligned_labels.append(-100)

            previous_word_id = word_id

        saved = processed_test[example_index]

        if encoded["input_ids"] != saved["input_ids"]:
            raise ValueError(
                f"Input ID mismatch at test example {example_index}"
            )

        if aligned_labels != saved["labels"]:
            raise ValueError(
                f"Label mismatch at test example {example_index}"
            )

                # Identify the original words represented in the
        # tokenized sequence, excluding special tokens.
        valid_word_ids = [
            word_id for word_id in word_ids
            if word_id is not None
        ]

        retained_word_count = (
            max(valid_word_ids) + 1
            if valid_word_ids else 0
        )

        reconstructed.append({
            "example_id": str(example["id"]),
            "tokens": example["tokens"][:retained_word_count],
            "word_ids": word_ids,
            "gold_token_labels": aligned_labels,
            "input_ids": encoded["input_ids"],
        })

    return reconstructed


def load_model_and_tokenizer(model_config, checkpoint_path):
    model_name = model_config["model_name"]

    tokenizer = AutoTokenizer.from_pretrained(
        str(checkpoint_path),
        use_fast=True,
    )

    base_model = AutoModelForTokenClassification.from_pretrained(
        model_name,
        num_labels=len(LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    model = PeftModel.from_pretrained(
        base_model,
        str(checkpoint_path),
        is_trainable=False,
    )

    return model, tokenizer


def predict_one_model(
    model_key,
    seed,
    config,
    original_test,
    device,
):
    print("\n" + "=" * 70)
    print(f"MODEL: {MODEL_NAMES[model_key]}")
    print(f"SEED: {seed}")
    print("=" * 70)

    model_config = config["models"][model_key]

    checkpoint_path = (
        ROOT / "results" / "checkpoints" / "final"
        / model_key / f"seed_{seed}" / "best"
    )

    dataset_path = ROOT / model_config["dataset_path"]
    processed = load_from_disk(str(dataset_path))
    processed_test = processed["test"]

    model, tokenizer = load_model_and_tokenizer(
        model_config,
        checkpoint_path,
    )

    reconstructed = reconstruct_and_verify(
        original_test,
        processed_test,
        tokenizer,
    )

    print("Tokenization and label alignment verified.")

    model.to(device)
    model.eval()

    word_rows = []
    entity_rows = []
    example_rows = []
    summary = []

    # Store token-level predictions and references
    # for verification against the original test metrics.
    all_predictions = []
    all_references = []

    for example_index, item in enumerate(reconstructed):
        saved = processed_test[example_index]

        input_ids = torch.tensor(
            [saved["input_ids"]],
            dtype=torch.long,
            device=device,
        )

        attention_mask = torch.tensor(
            [saved["attention_mask"]],
            dtype=torch.long,
            device=device,
        )

        inputs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }

        if "token_type_ids" in saved:
            inputs["token_type_ids"] = torch.tensor(
                [saved["token_type_ids"]],
                dtype=torch.long,
                device=device,
            )

        with torch.no_grad():
            outputs = model(**inputs)

        token_predictions = torch.argmax(
            outputs.logits,
            dim=-1,
        )[0].cpu().tolist()

        all_predictions.append(token_predictions)
        all_references.append(saved["labels"])

        words = item["tokens"]
        word_ids = item["word_ids"]

        gold_labels = []
        predicted_labels = []
        word_positions = []

        for token_index, word_id in enumerate(word_ids):
            if word_id is None:
                continue

            gold_id = saved["labels"][token_index]

            if gold_id == -100:
                continue

            # First subtoken only
            gold_labels.append(ID2LABEL[gold_id])
            predicted_labels.append(
                ID2LABEL[token_predictions[token_index]]
            )
            word_positions.append(word_id)

        if len(gold_labels) != len(predicted_labels):
            raise ValueError("Gold/prediction alignment error.")

        # Compare only words represented in the model input.
        retained_words = [words[i] for i in word_positions]

        if word_positions != list(range(len(word_positions))):
            raise ValueError(
                f"Unexpected word alignment at example {example_index}"
            )

        gold_entities = extract_entities(gold_labels)
        pred_entities = extract_entities(predicted_labels)

        correct, fp, fn = classify_entity_errors(
            gold_entities,
            pred_entities,
        )

        for position, (word, gold, pred) in enumerate(
            zip(retained_words, gold_labels, predicted_labels)
        ):
            word_rows.append({
                "model": model_key,
                "seed": seed,
                "example_id": item["example_id"],
                "word_position": position,
                "word": word,
                "gold_label": gold,
                "predicted_label": pred,
                "is_correct": gold == pred,
            })

        sentence = " ".join(retained_words)

        for entity_type, start, end in sorted(correct):
            entity_rows.append({
                "model": model_key,
                "seed": seed,
                "example_id": item["example_id"],
                "error_type": "CORRECT",
                "entity_type": entity_type,
                "start": start,
                "end": end,
                "entity_text": " ".join(retained_words[start:end]),
                "sentence": sentence,
            })

        for entity_type, start, end in sorted(fp):
            entity_text = " ".join(retained_words[start:end])

            entity_rows.append({
                "model": model_key,
                "seed": seed,
                "example_id": item["example_id"],
                "error_type": "FALSE_POSITIVE",
                "entity_type": entity_type,
                "start": start,
                "end": end,
                "entity_text": entity_text,
                "sentence": sentence,
            })

            example_rows.append({
                "model": model_key,
                "seed": seed,
                "example_id": item["example_id"],
                "error_type": "FALSE_POSITIVE",
                "entity_type": entity_type,
                "entity_text": entity_text,
                "sentence": sentence,
            })

        for entity_type, start, end in sorted(fn):
            entity_text = " ".join(retained_words[start:end])

            entity_rows.append({
                "model": model_key,
                "seed": seed,
                "example_id": item["example_id"],
                "error_type": "FALSE_NEGATIVE",
                "entity_type": entity_type,
                "start": start,
                "end": end,
                "entity_text": entity_text,
                "sentence": sentence,
            })

            example_rows.append({
                "model": model_key,
                "seed": seed,
                "example_id": item["example_id"],
                "error_type": "FALSE_NEGATIVE",
                "entity_type": entity_type,
                "entity_text": entity_text,
                "sentence": sentence,
            })

        summary.append({
            "model": model_key,
            "seed": seed,
            "example_id": item["example_id"],
            "correct_entities": len(correct),
            "false_positives": len(fp),
            "false_negatives": len(fn),
        })


    # Verify against the recorded test metrics for this exact run.
    metrics = compute_entity_metrics(
        all_predictions,
        all_references,
    )

    expected = load_expected_test_metrics(model_key, seed)

    print("\nRECOMPUTED TEST METRICS")
    print("-" * 50)

    for metric in ["precision", "recall", "f1"]:
        print(f"{metric.capitalize()}: {metrics[metric]:.6f}")

    print("\nRECORDED TEST METRICS")
    print("-" * 50)

    for metric in ["precision", "recall", "f1"]:
        print(f"{metric.capitalize()}: {expected[metric]:.6f}")

    print("\nMETRIC VERIFICATION")
    print("-" * 50)

    verification_passed = True

    for metric in ["precision", "recall", "f1"]:
        difference = abs(metrics[metric] - expected[metric])
        passed = difference < 0.00001

        if not passed:
            verification_passed = False

        print(
            f"{metric.capitalize()}: "
            f"{'PASS' if passed else 'CHECK'} "
            f"(difference: {difference:.8f})"
        )

    if not verification_passed:
        raise ValueError(
            "Recomputed metrics do not match the recorded test metrics."
        )

    del model
    del tokenizer

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"\nProcessed examples: {len(reconstructed)}")
    print(f"Word-level rows: {len(word_rows)}")
    print(f"Entity-level rows: {len(entity_rows)}")

    return word_rows, entity_rows, example_rows, summary


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        choices=list(MODEL_NAMES.keys()),
        required=True,
    )
    parser.add_argument(
        "--seed",
        type=int,
        choices=SEEDS,
        required=True,
    )

    args = parser.parse_args()

    config = load_config()
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    if device.type != "cuda":
        raise RuntimeError("CUDA GPU is required for this analysis.")

    print(f"GPU: {torch.cuda.get_device_name(0)}")

    original_test = load_original_test()

    word_rows, entity_rows, example_rows, summary = predict_one_model(
        args.model,
        args.seed,
        config,
        original_test,
        device,
    )

    suffix = f"{args.model}_seed_{args.seed}"

    write_csv(
        OUTPUT_DIR / f"word_predictions_{suffix}.csv",
        word_rows,
    )

    write_csv(
        OUTPUT_DIR / f"entity_errors_{suffix}.csv",
        entity_rows,
    )

    write_csv(
        OUTPUT_DIR / f"error_examples_{suffix}.csv",
        example_rows,
    )

    write_csv(
        OUTPUT_DIR / f"error_summary_{suffix}.csv",
        summary,
    )

    print("\nERROR ANALYSIS COMPLETED.")


if __name__ == "__main__":
    main()
