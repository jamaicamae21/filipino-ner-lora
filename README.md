# Filipino Named Entity Recognition with LoRA

Comparative evaluation of three multilingual encoder models fine-tuned using Low-Rank Adaptation (LoRA) for Filipino Named Entity Recognition (NER), alongside a feature-based Conditional Random Field (CRF) baseline.

The study evaluates the following models:

- **XLM-RoBERTa + LoRA**
- **mDeBERTa + LoRA**
- **SEA-LION ModernBERT + LoRA**
- **Conditional Random Field (CRF)** baseline

The experiments examine entity-level recognition performance, model stability across random seeds, and prediction errors across different entity categories.

## Dataset

The study uses the [TLUnified-NER dataset](https://huggingface.co/datasets/ljvmiranda921/tlunified-ner), containing Filipino text annotated for named entity recognition.

Three named entity categories are considered:

| Entity | Description |
|---|---|
| PER | Person |
| ORG | Organization |
| LOC | Location |

The dataset uses BIO tagging to identify entity boundaries and categories.

### Dataset distribution

| Split | Sentences |
|---|---:|
| Training | 6,252 |
| Validation | 782 |
| Test | 782 |
| **Total** | **7,816** |

The same dataset splits are used for all four models to support consistent comparisons.

Encoder-specific preprocessing applies each model's tokenizer and aligns word-level BIO annotations with the resulting tokenized sequences.

## Repository Structure

| Directory | Purpose |
|---|---|
| `configs/` | Final encoder experiment configuration and retained pilot configuration |
| `data/` | Processed encoder and CRF datasets |
| `models/` | Saved CRF models |
| `results/` | Encoder checkpoints, training logs, evaluation metrics, error analyses, and figures |
| `src/` | Centralized encoder training, shared NER utilities, and repository path management |
| `scripts/data_preprocessing/` | Dataset exploration, inspection, and processed dataset validation |
| `scripts/crf/` | CRF feature extraction, data preparation, training, tuning, and evaluation |
| `scripts/encoders/xlm_roberta/` | XLM-RoBERTa dataset preparation and diagnostics |
| `scripts/encoders/mdeberta/` | mDeBERTa dataset preparation and diagnostics |
| `scripts/encoders/sealion_modernbert/` | SEA-LION ModernBERT dataset preparation and diagnostics |
| `scripts/encoders/shared/` | Cross-model diagnostics and shared utility tests |
| `scripts/evaluation/` | Encoder evaluation, result consolidation, and metric summaries |
| `scripts/error_analysis/` | Encoder and CRF prediction error analysis |
| `scripts/visualization/` | Preprocessing diagnostics and experimental visualizations |

The repository uses a centralized encoder training pipeline in `src/train.py`, with shared utilities in `src/utils.py` and repository path handling in `src/project_paths.py`.

## Installation and Environment

The experiments were developed using Python and the PyTorch ecosystem.

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

Encoder training and inference are designed for CUDA-enabled PyTorch. CPU execution may be possible for some operations but can be significantly slower.

Some preprocessing and diagnostic scripts require access to the original Hugging Face dataset, pretrained tokenizers, or locally cached copies.

All commands below should be executed from the repository root.

## Recommended Execution Order

The following commands document the experimental workflow.

**Note:** Some commands generate or overwrite experimental artifacts. Existing saved results can be inspected without rerunning training or evaluation.

### 1. Dataset Preprocessing

Explore the original dataset, prepare encoder-specific datasets, and validate the processed splits.

```bash
python scripts/data_preprocessing/explore_dataset.py

python scripts/encoders/xlm_roberta/prepare_dataset.py
python scripts/encoders/mdeberta/prepare_mdeberta.py
python scripts/encoders/sealion_modernbert/prepare_sealion.py

python scripts/data_preprocessing/validate_datasets.py
```

The preprocessing pipeline generates model-specific representations while preserving the original dataset splits.

### 2. CRF Baseline

The CRF baseline uses manually engineered word-level and contextual features.

Prepare the CRF datasets:

```bash
python scripts/crf/prepare_crf_data.py
```

Train the baseline model:

```bash
python scripts/crf/train_crf_baseline.py
```

Evaluate baseline validation performance:

```bash
python scripts/crf/evaluate_crf_validation.py
```

Perform hyperparameter tuning:

```bash
python scripts/crf/tune_crf.py
```

Evaluate the tuned CRF model on the test split:

```bash
python scripts/crf/evaluate_crf_test.py
```

CRF experiments use the same training, validation, and test splits as the encoder models.

### 3. Encoder Training

The three encoder models use a centralized training implementation with model-specific configurations.

The final experiments use three random seeds:

- `42`
- `123`
- `456`

Run the shared utility tests:

```bash
python scripts/encoders/shared/test_utils.py
```

Train an individual model and seed:

```bash
python -m src.train --model xlm_roberta --seed 42
```

Other supported model identifiers are:

- `mdeberta`
- `sealion_modernbert`

Repeat training for each model and seed combination using the settings defined in `configs/final_config.json`.

Training checkpoints and logs are saved under `results/`.

### 4. Encoder Evaluation

Consolidate training results:

```bash
python scripts/evaluation/consolidate_results.py
```

Evaluate the saved encoder checkpoints:

```bash
python scripts/evaluation/evaluate_test.py
```

By default, the evaluator processes the configured model and seed combinations.

Individual evaluations can also be specified:

```bash
python scripts/evaluation/evaluate_test.py --model xlm_roberta --seed 42
```

Summarize the test results:

```bash
python scripts/evaluation/summarize_test_results.py
```

### 5. Error Analysis

The error analysis examines incorrect entity predictions and differences between the models.

For encoder models, run error analysis for each model and seed:

```bash
python scripts/error_analysis/error_analysis.py --model xlm_roberta --seed 42
```

Consolidate encoder error analysis results:

```bash
python scripts/error_analysis/consolidate_error_analysis.py
```

For the CRF baseline, run:

```bash
python scripts/error_analysis/analyze_crf_errors.py
python scripts/error_analysis/classify_crf_errors.py
python scripts/error_analysis/export_crf_error_examples.py
python scripts/error_analysis/summarize_crf_error_patterns.py
```

These scripts support examination of entity recognition errors, including missed entities, spurious predictions, boundary errors, and entity-type errors.

### 6. Visualization

The visualization scripts generate figures for dataset characteristics, model comparisons, and error analysis.

Preprocessing and tokenization diagnostics:

```bash
python scripts/visualization/preprocess.py
python scripts/visualization/sequence_analysis.py
python scripts/visualization/truncation_analysis.py
```

CRF performance visualization:

```bash
python scripts/visualization/visualize_crf_results.py
```

Four-model comparison:

```bash
python scripts/visualization/visualize_four_model_comparison.py
```

Confusion matrices:

```bash
python scripts/visualization/visualize_confusion_matrices.py
```

Entity word clouds and frequency distributions:

```bash
python scripts/visualization/visualize_entity_wordclouds.py
```

Generated figures are organized under `results/figures/`, including:

- `crf/`
- `four_model_comparison/`
- `confusion_matrices/`
- `wordclouds/`

Figures are exported in PNG, PDF, and SVG formats where supported.

The word cloud script also exports entity frequency statistics to CSV.

For detailed script descriptions, input requirements, and output locations, see the [Scripts Guide](scripts/README.md).

## Evaluation Methodology

Model performance is evaluated using strict entity-level precision, recall, and F1-score.

A predicted entity is counted as correct only when its entity type and complete span match the ground-truth annotation.

The evaluation considers:

- Overall entity-level precision
- Overall entity-level recall
- Overall entity-level F1-score
- Per-entity performance for PER, ORG, and LOC
- Model performance across random seeds
- Token-level confusion patterns
- Entity-level prediction errors

The encoder experiments are conducted using three random seeds to assess performance variability.

The CRF baseline is reported as a single-run experiment.

## Experimental Results

The following table summarizes the saved final test results.

| Model | Entity-Level Test F1 |
|---|---:|
| CRF | 85.62% |
| XLM-RoBERTa + LoRA | **87.75%** |
| mDeBERTa + LoRA | 87.69% |
| SEA-LION ModernBERT + LoRA | 85.56% |

**Note:** Encoder results represent the mean test F1-score across three random seeds. The CRF result is from a single run. Values are rounded to two decimal places.

XLM-RoBERTa and mDeBERTa achieved similar mean F1-scores, while SEA-LION ModernBERT performed close to the CRF baseline.

These results describe the observed performance on the selected dataset and experimental configurations.

Detailed metrics, per-entity results, and seed-level summaries are available in the `results/` directory.

## Saved Outputs

### CRF Results

The active CRF workflow reads and writes experimental artifacts under:

`results/crf/`

Archived CRF experimental artifacts are stored under:

`results/crf_only/`

CRF visualization scripts select a complete input set from either directory, prioritizing the active directory when all required files are available.

This prevents combining incomplete or mismatched artifacts from different CRF experiments.

### Encoder Checkpoints

Encoder checkpoints follow the directory structure:

```text
results/checkpoints/final/<model>/seed_<seed>/best/
```

Training logs, evaluation summaries, prediction tables, and consolidated error analysis results are stored under `results/`.

The repository also includes saved summaries such as:

- `results/final_test_model_summary.csv`
- `results/final_test_run_summary.csv`
- `results/error_analysis/consolidated/all_word_predictions.csv`

These files support model comparisons and analysis without requiring the models to be retrained.

## Reproducibility

The repository provides scripts for reproducing the preprocessing, CRF experiments, encoder training, evaluation, error analysis, and visualization workflows.

The following components have been validated after repository reorganization:

- Python syntax and import resolution
- Shared NER utility functions
- CRF feature extraction and dynamic loading
- Processed dataset validation for all three encoder models
- Centralized training and evaluation command-line interfaces
- Saved evaluation and prediction file accessibility
- All seven visualization scripts

All seven visualization scripts successfully generated their expected figures in isolated test environments.

### Current Limitations

Full end-to-end encoder inference could not be revalidated in the tested checkout because the nine trained adapter checkpoints were unavailable.

Regenerating the consolidated encoder error analysis tables requires intermediate per-run CSV files that were also unavailable in the tested checkout.

However, the saved model summaries, consolidated prediction tables, and existing experimental figures remain available for inspection and analysis.

These limitations concern the availability of saved experimental artifacts rather than the repository's script organization.

## Project Scope

This repository supports research on parameter-efficient fine-tuning for Filipino Named Entity Recognition through a comparison of multilingual encoder models and a statistical CRF baseline.

The experimental analysis focuses on recognition accuracy, performance consistency, and model-specific error patterns in a low-resource language setting.