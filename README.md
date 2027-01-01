# Comparative Evaluation of Modern Multilingual Encoder Models for Filipino Named Entity Recognition

A comparative evaluation of three multilingual pretrained encoder models adapted using Low-Rank Adaptation (LoRA) for Filipino Named Entity Recognition (NER), alongside a feature-based Conditional Random Field (CRF) baseline.

The study evaluates the following models:

- **XLM-RoBERTa-base + LoRA**
- **mDeBERTa-v3-base + LoRA**
- **SEA-LION ModernBERT-300M + LoRA**
- **Conditional Random Field (CRF)** baseline

The experiments examine entity-level recognition performance, consistency across random seeds, computational efficiency, and prediction errors across different entity categories.

## Dataset

The study uses the [TLUnified-NER dataset](https://huggingface.co/datasets/ljvmiranda921/tlunified-ner), an annotated Tagalog news-domain dataset for named entity recognition.

Three named entity categories are considered:

| Entity | Description |
|---|---|
| PER | Person |
| ORG | Organization |
| LOC | Location |

The dataset uses the BIO (Beginning, Inside, Outside) tagging scheme to identify entity boundaries and categories.

### Dataset Distribution

| Split | Sentences | Percentage |
|---|---:|---:|
| Training | 6,252 | 80% |
| Validation | 782 | 10% |
| Test | 782 | 10% |
| **Total** | **7,816** | **100%** |

The same dataset splits are used for all four models to support consistent comparisons.

Encoder-specific preprocessing applies each model's tokenizer and aligns word-level BIO annotations with the resulting subword sequences. The maximum sequence length is set to 256 tokens. The first subword retains the original BIO label, while continuation subwords and special tokens are assigned `-100` to exclude them from the training loss.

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

## Experimental Workflow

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

The CRF baseline uses manually engineered word-level and contextual features to perform sequence labeling.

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

The three pretrained encoder models are independently adapted using LoRA. The pretrained backbone weights are mostly frozen, while the LoRA adapters and token-classification head are trainable.

The final experiments use the following configuration:

| Parameter | Setting |
|---|---|
| LoRA rank (r) | 8 |
| LoRA alpha (α) | 16 |
| LoRA dropout | 0.1 |
| Maximum epochs | 20 |
| Effective batch size | 16 |
| Random seeds | 42, 123, 456 |
| Maximum sequence length | 256 |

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

Figures are exported in PNG, PDF, and SVG formats where supported. The word cloud script also exports entity frequency statistics to CSV.

For detailed script descriptions, input requirements, and output locations, see the [Scripts Guide](scripts/README.md).

## Evaluation Methodology

Model performance is evaluated using strict entity-level precision, recall, and F1-score.

A predicted entity is counted as correct only when its entity type and complete span match the ground-truth annotation.

The evaluation considers:

- Overall entity-level precision, recall, and F1-score
- Per-entity performance for PER, ORG, and LOC
- Encoder performance across three random seeds
- Token-level BIO confusion patterns
- Entity-level prediction errors
- Computational efficiency, including training duration, peak GPU memory, and test-evaluation time

Encoder checkpoint selection uses custom validation entity-level F1-score and early stopping. Final encoder test predictions are evaluated using strict IOB2 sequence evaluation. This keeps checkpoint selection distinct from final test scoring.

The three encoder models are evaluated across three random seeds. The CRF baseline is reported as a single-run experiment.

## Experimental Results

### Overall Entity-Level Performance

The following table summarizes the final test results.

| Model | Precision | Recall | F1-score |
|---|---:|---:|---:|
| CRF | **87.4%** | 83.9% | 85.62% |
| XLM-RoBERTa + LoRA | 86.8% | **88.7%** | **87.75%** |
| mDeBERTa + LoRA | 86.8% | 88.6% | 87.69% |
| SEA-LION ModernBERT + LoRA | 83.6% | 87.6% | 85.56% |

Encoder results represent the mean test F1-score across three random seeds. The CRF result is from a single run.

XLM-RoBERTa and mDeBERTa achieved comparable leading F1-scores. XLM-RoBERTa obtained the highest mean F1-score and recall, while CRF achieved the highest precision.

### Per-Entity Performance

| Model | PER F1 | ORG F1 | LOC F1 |
|---|---:|---:|---:|
| XLM-RoBERTa + LoRA | 91.7% | **78.2%** | **88.7%** |
| mDeBERTa + LoRA | **92.0%** | 78.1% | 87.9% |
| SEA-LION ModernBERT + LoRA | 90.9% | 73.8% | 86.2% |
| CRF | 90.6% | 76.5% | 83.5% |

Person recognition achieved the strongest performance across the models, while organization recognition remained the most challenging entity category.

### Performance Stability Across Seeds

| Model | Mean F1-score | Standard Deviation |
|---|---:|---:|
| XLM-RoBERTa + LoRA | **87.75%** | ±0.15 percentage points |
| mDeBERTa + LoRA | 87.69% | **±0.04 percentage points** |
| SEA-LION ModernBERT + LoRA | 85.56% | ±0.37 percentage points |

XLM-RoBERTa obtained the highest mean F1-score, while mDeBERTa showed the lowest variability across the three seeds. SEA-LION ModernBERT exhibited the highest variability.

### Computational Efficiency

The encoder efficiency measurements are summarized below.

| Model | Training Time | Peak GPU Memory | Test Evaluation Time |
|---|---:|---:|---:|
| XLM-RoBERTa + LoRA | 20.93 min | **1.2754 GB** | **2.34 s** |
| mDeBERTa + LoRA | 38.09 min | 1.4518 GB | 4.18 s |
| SEA-LION ModernBERT + LoRA | **19.62 min** | 1.4477 GB | 3.68 s |

SEA-LION ModernBERT had the shortest training time, while XLM-RoBERTa used the least peak GPU memory and achieved the fastest test evaluation.

For the CRF baseline, the best-tuned configuration used `c1 = 0.01` and `c2 = 0.1`, achieving a validation F1-score of 87.07%.

| CRF Measurement | Time |
|---|---:|
| Best-tuned configuration training | 19.01 s |
| Average training time across nine configurations | 19.99 s |
| Full hyperparameter tuning sweep | 179.87 s |

CRF timings are reported separately from encoder timings.

## Error Analysis

### Common Encoder Error Patterns

The token-level BIO confusion matrix analysis identified recurring prediction patterns across the encoder models:

- False-positive organization predictions, where non-entity tokens were classified as ORG.
- Entity tokens incorrectly classified as non-entities (`O`).
- Organization-start labels (`B-ORG`) remained challenging across models.
- Person recognition was generally strong across the encoder models.

XLM-RoBERTa showed strong person and location recognition, with relatively few location misclassifications. mDeBERTa showed consistent performance across seeds, while SEA-LION ModernBERT exhibited greater variability in some entity-label predictions.

### CRF Error Analysis

The CRF confusion matrix showed that approximately 86% of token-level errors involved the `O` label, consisting of missed entity tokens and false entity predictions.

The `B-ORG` label was the most challenging BIO label, with 77.1% correctly classified and 19.6% predicted as `O`.

At the entity level, missed entities accounted for 48.4% of the recorded CRF error events, followed by spurious predictions (31.7%), boundary errors (15.9%), and entity-type errors (4.0%). ORG had the highest unmatched error count among the three entity categories.

### Comparative Entity-Level Errors

| Model | False Positives | False Negatives | Total Errors |
|---|---:|---:|---:|
| XLM-RoBERTa + LoRA | 213 | 178 | **391** |
| mDeBERTa + LoRA | 214 | 179 | 393 |
| CRF | 192 | 254 | 446 |
| SEA-LION ModernBERT + LoRA | 270 | 196 | 466 |

XLM-RoBERTa and mDeBERTa recorded the fewest total entity-level errors. CRF had the highest number of false negatives, while SEA-LION ModernBERT had the highest number of false positives.

## Saved Outputs

### CRF Results

The active CRF workflow reads and writes experimental artifacts under:

`results/crf/`

Archived CRF experimental artifacts are stored under:

`results/crf_only/`

CRF visualization scripts select a complete input set from either directory, prioritizing the active directory when all required files are available. This prevents combining incomplete or mismatched artifacts from different CRF experiments.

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

## Project Scope and Contributions

This study provides an empirical comparison of selected multilingual pretrained encoder models adapted using LoRA for Tagalog news-domain Named Entity Recognition.

The main contributions include:

1. A comparative evaluation of XLM-RoBERTa, mDeBERTa, and SEA-LION ModernBERT using a shared dataset and experimental setup.
2. A feature-based CRF reference baseline for comparison with pretrained encoder models.
3. An assessment of entity-level performance and consistency across random seeds.
4. An analysis of model-specific prediction errors across PER, ORG, and LOC categories.
5. A comparison of computational efficiency in terms of training time, peak GPU memory, and test-evaluation time.

The study is limited to Tagalog news text and three entity categories. Generalizability to informal, code-switched, and other Filipino text domains remains unverified. The experiments also do not include a full fine-tuning comparison.

Future work may explore additional Filipino text domains and entity categories, alternative LoRA configurations, full fine-tuning, and targeted data augmentation to improve organization entity recognition.