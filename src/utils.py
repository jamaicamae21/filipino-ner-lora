
import random
import numpy as np
import torch

from transformers import set_seed as hf_set_seed
from transformers import DataCollatorForTokenClassification


# ============================================================
# LABEL CONFIGURATION
# ============================================================

LABELS = [
    "O",
    "B-PER",
    "I-PER",
    "B-ORG",
    "I-ORG",
    "B-LOC",
    "I-LOC",
]

LABEL2ID = {label: idx for idx, label in enumerate(LABELS)}
ID2LABEL = {idx: label for idx, label in enumerate(LABELS)}


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_random_seed(seed: int = 42):
    """
    Set random seeds for reproducible experiments.
    """

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    hf_set_seed(seed)

    print(f"Random seed set to: {seed}")


# ============================================================
# DATA COLLATOR
# ============================================================

def create_data_collator(tokenizer):
    """
    Create a dynamic-padding collator for token classification.

    - Pads input sequences to the longest sequence in each batch.
    - Pads labels using -100 so padded positions are ignored by loss.
    - Preserves token_type_ids when provided by the tokenizer.
    """

    return DataCollatorForTokenClassification(
        tokenizer=tokenizer,
        padding=True,
        label_pad_token_id=-100,
        return_tensors="pt",
    )


# ============================================================
# ENTITY EXTRACTION
# ============================================================

def extract_entities(label_sequence):
    """
    Extract BIO entities as (entity_type, start, end) tuples.

    Positions are based on the sequence of non-ignored labels.
    An orphan I- tag is treated as the beginning of a new entity.
    """

    entities = set()

    current_type = None
    current_start = None

    def close_entity(end_position):
        nonlocal current_type, current_start

        if current_type is not None:
            entities.add(
                (current_type, current_start, end_position)
            )

        current_type = None
        current_start = None

    for position, label in enumerate(label_sequence):

        if label == "O" or "-" not in label:
            close_entity(position - 1)
            continue

        prefix, entity_type = label.split("-", 1)

        if prefix == "B":
            close_entity(position - 1)

            current_type = entity_type
            current_start = position

        elif prefix == "I":

            if current_type == entity_type:
                continue

            # Handle an I-tag without a matching preceding B-tag.
            close_entity(position - 1)

            current_type = entity_type
            current_start = position

        else:
            close_entity(position - 1)

    close_entity(len(label_sequence) - 1)

    return entities


# ============================================================
# ENTITY-LEVEL EVALUATION
# ============================================================


def compute_entity_metrics(predictions, references, id2label=None):
    """
    Compute strict entity-level micro and per-entity-type
    Precision, Recall, and F1.

    Entities must match exactly in entity type and span.
    Positions labeled -100 are ignored.

    Returns metrics on a 0-to-1 scale.
    """

    if id2label is None:
        id2label = ID2LABEL

    if len(predictions) != len(references):
        raise ValueError(
            "Predictions and references must have equal lengths."
        )

    entity_types = ["PER", "ORG", "LOC"]

    true_entities = set()
    predicted_entities = set()

    for sequence_idx, (pred_sequence, ref_sequence) in enumerate(
        zip(predictions, references)
    ):
        if len(pred_sequence) != len(ref_sequence):
            raise ValueError(
                f"Sequence length mismatch at example {sequence_idx}."
            )

        pred_labels = []
        ref_labels = []

        for pred_id, ref_id in zip(pred_sequence, ref_sequence):
            if int(ref_id) == -100:
                continue

            pred_labels.append(id2label[int(pred_id)])
            ref_labels.append(id2label[int(ref_id)])

        for entity in extract_entities(ref_labels):
            true_entities.add((sequence_idx, *entity))

        for entity in extract_entities(pred_labels):
            predicted_entities.add((sequence_idx, *entity))

    def calculate_metrics(true_set, predicted_set):
        tp = len(true_set & predicted_set)
        fp = len(predicted_set - true_set)
        fn = len(true_set - predicted_set)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        return {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
        }

    # Overall micro-averaged metrics
    overall_metrics = calculate_metrics(
        true_entities,
        predicted_entities,
    )

    # Metrics for each entity type
    per_entity_metrics = {}

    for entity_type in entity_types:
        true_type = {
            entity for entity in true_entities
            if entity[1] == entity_type
        }

        predicted_type = {
            entity for entity in predicted_entities
            if entity[1] == entity_type
        }

        per_entity_metrics[entity_type] = calculate_metrics(
            true_type,
            predicted_type,
        )

    return {
        **overall_metrics,
        "per_entity": per_entity_metrics,
    }
