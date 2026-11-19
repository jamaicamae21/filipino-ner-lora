# Script guide

Run these commands from the repository root. Scripts that need repository files also support direct invocation by absolute path from another working directory. Preparation, training, evaluation, error analysis, and visualization can write to the documented destinations.

## Dataset exploration and validation

```text
python scripts/data_preprocessing/explore_dataset.py
python scripts/data_preprocessing/inspect_crf_dataset.py
python scripts/data_preprocessing/validate_datasets.py
```

The first two scripts inspect the original `ljvmiranda921/tlunified-ner` dataset. Run validation after preparing all three encoder datasets.

## Encoder preparation and diagnostics

Preparation writes to `data/processed/<model>/`. The forward and backward diagnostics use those datasets and the corresponding pretrained models. The shared scripts inspect all three models or their training inputs, or check BIO label mappings, seeding, and entity metrics.

```text
python scripts/encoders/xlm_roberta/prepare_dataset.py
python scripts/encoders/xlm_roberta/test_xlmr_forward.py
python scripts/encoders/xlm_roberta/test_xlmr_backward.py

python scripts/encoders/mdeberta/test_mdeberta_tokenizer.py
python scripts/encoders/mdeberta/prepare_mdeberta.py
python scripts/encoders/mdeberta/test_mdeberta_backward.py

python scripts/encoders/sealion_modernbert/test_sealion_tokenizer.py
python scripts/encoders/sealion_modernbert/prepare_sealion.py
python scripts/encoders/sealion_modernbert/test_sealion_forward.py
python scripts/encoders/sealion_modernbert/test_sealion_backward.py

python scripts/encoders/shared/inspect_lora_modules.py
python scripts/encoders/shared/test_lora.py
python scripts/encoders/shared/test_pretrained_loading.py
python scripts/encoders/shared/inspect_training_datasets.py
python scripts/encoders/shared/test_utils.py
```

## CRF preparation, training, and evaluation

```text
python scripts/crf/crf_features.py
python scripts/crf/prepare_crf_data.py
python scripts/crf/train_crf_baseline.py
python scripts/crf/evaluate_crf_validation.py
python scripts/crf/tune_crf.py
python scripts/crf/evaluate_crf_test.py
```

The optional feature demo prints sample features. CRF preparation loads the sibling feature module and writes split pickles to `data/processed/crf/`. Baseline training and tuning write models to `models/crf/`. Validation evaluates the baseline, and test evaluation uses the tuned checkpoint. Tuning and evaluation write to `results/crf/`.

## Encoder training and evaluation

```text
python src/train.py --model xlm_roberta --seed 42
python scripts/evaluation/consolidate_results.py
python scripts/evaluation/evaluate_test.py
python scripts/evaluation/summarize_test_results.py
```

Run the trainer for each model (`xlm_roberta`, `mdeberta`, `sealion_modernbert`) and seed (`42`, `123`, `456`) in `configs/final_config.json`. It writes adapters and tokenizers to `results/checkpoints/final/<model>/seed_<seed>/best/` and training logs to `results/logs/`.

Consolidation reads the training logs and writes validation summaries. The test evaluator reads the adapters and processed test splits and writes test metrics under `results/`. It evaluates all configured model and seed pairs by default. Use `--model` and `--seed` to select runs and `--batch-size` to override the batch size. The summarizer writes the model summary and a readable copy of the run summary. Encoder training, test evaluation, and error analysis require CUDA.

The historical recovery command expects a single-row test summary containing the SEA-LION seed-456 result. It reconstructs eight other rows from recorded metrics. The checked-in summary already contains nine rows.

```text
python scripts/evaluation/recover_test_results.py
```

## Error analysis

```text
python scripts/error_analysis/error_analysis.py --model xlm_roberta --seed 42
python scripts/error_analysis/consolidate_error_analysis.py

python scripts/error_analysis/analyze_crf_errors.py
python scripts/error_analysis/classify_crf_errors.py
python scripts/error_analysis/export_crf_error_examples.py
python scripts/error_analysis/summarize_crf_error_patterns.py
```

Run encoder error analysis once per model and seed before consolidation. It uses the saved checkpoint and recorded test metrics for that run. The per-run CSVs go under `results/error_analysis/` and the combined tables under `results/error_analysis/consolidated/`.

For CRF, run the first two CRF error commands after test evaluation. The last two consume the classified errors. These commands read and write within `results/crf/`, keeping derived results with their inputs.

## Visualization

```text
python scripts/visualization/preprocess.py
python scripts/visualization/sequence_analysis.py
python scripts/visualization/truncation_analysis.py

python scripts/visualization/visualize_crf_results.py
python scripts/visualization/visualize_four_model_comparison.py
python scripts/visualization/visualize_confusion_matrices.py
python scripts/visualization/visualize_entity_wordclouds.py
```

`preprocess.py`, `sequence_analysis.py`, and `truncation_analysis.py` plot XLM-R token alignment, sequence lengths, and truncation. `visualize_crf_results.py` reads CRF test metrics, tuning results, and classified errors. `visualize_four_model_comparison.py` combines encoder test summaries and CRF metrics and error summaries. `visualize_confusion_matrices.py` compares consolidated encoder word predictions with CRF test predictions. `visualize_entity_wordclouds.py` builds word clouds from the original training split. Outputs go under `results/figures/`.

Each visualization that reads CRF artifacts uses one complete CRF input set from a single directory. It reports its source and prefers the active `results/crf/` set when complete. Otherwise it can use a complete archived set in `results/crf_only/`.

## Adding scripts

Keep existing filenames when moving scripts and update their documented commands. Use descriptive snake_case names for new scripts. Put model-specific dataset preparation and diagnostics with the corresponding encoder, keep training in `src/train.py`, and use the shared repository paths for root-relative inputs and outputs.
