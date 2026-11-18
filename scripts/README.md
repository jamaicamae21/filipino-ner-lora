# Scripts Directory Guide

This directory contains the Python scripts used in the Filipino Named Entity Recognition (NER) comparative evaluation project.

The project evaluates three transformer-based encoder models and a Conditional Random Field (CRF) baseline.

To maintain consistency and avoid duplicate filenames, all contributors must follow the naming conventions below.

## 1. Naming Convention

Use descriptive filenames with lowercase letters and underscores (`snake_case`).

**Do not use sequential numbers in filenames.**

Use the following prefixes:

| Prefix | Purpose | Example |
|---|---|---|
| `data_` | Dataset exploration, preprocessing, and preparation | `data_prepare_dataset.py` |
| `diag_` | Diagnostics, compatibility checks, and model tests | `diag_test_lora.py` |
| `enc_` | Transformer encoder experiments | `enc_train_models.py` |
| `crf_` | CRF feature extraction, training, and evaluation | `crf_train_baseline.py` |
| `eval_` | Comparative evaluation, metrics, and error analysis | `eval_compare_models.py` |
| `archive_` | Historical or superseded scripts retained for reference | `archive_encoder_evaluation_before_fix.py` |

## 2. Script Ownership and Responsibilities

### Shared Scripts

- `data_`: Dataset exploration and preparation shared across experimental approaches.
- `diag_`: General diagnostics and compatibility testing.
- `eval_`: Comparative evaluation, consolidated results, and reporting.

### Encoder Experiments

- `enc_`: Scripts specifically related to XLM-RoBERTa, mDeBERTa, and SEA-LION ModernBERT experiments.

### CRF Baseline

- `crf_`: Scripts specifically related to CRF feature extraction, dataset preparation, training, tuning, evaluation, and error analysis.

## 3. Filename Guidelines

1. Use descriptive names that clearly indicate the script's purpose.
2. Do not use sequential numbering.
3. Avoid duplicate filenames.
4. Use the appropriate prefix for every new script.
5. Keep historical scripts using the `archive_` prefix.
6. Do not overwrite existing scripts without reviewing their purpose and dependencies.
7. Update any script references when renaming or moving files.

## 4. Adding New Scripts

Before adding a new script:

1. Check whether a similar script already exists.
2. Select the appropriate filename prefix.
3. Use a descriptive filename.
4. Check dependencies and file paths.
5. Test the script before committing changes.

Examples:

```text
crf_analyze_new_errors.py
crf_compare_features.py
enc_compare_predictions.py
enc_train_new_model.py
eval_compare_all_models.py
data_validate_new_dataset.py