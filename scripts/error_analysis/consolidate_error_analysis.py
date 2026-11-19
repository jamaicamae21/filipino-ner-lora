
import pandas as pd
import sys
from pathlib import Path

# Make repository imports available when invoked by file path.
if not __package__:
    sys.path.insert(0, str(next(
        parent for parent in Path(__file__).resolve().parents
        if (parent / "src" / "project_paths.py").is_file()
    )))

from src.project_paths import ROOT

INPUT_DIR = ROOT / "results" / "error_analysis"
OUTPUT_DIR = ROOT / "results" / "error_analysis" / "consolidated"

MODELS = [
    "xlm_roberta",
    "mdeberta",
    "sealion_modernbert",
]

SEEDS = [42, 123, 456]


def load_all_files(prefix):
    """Load and combine the nine files for one output category."""

    frames = []

    for model in MODELS:
        for seed in SEEDS:
            path = INPUT_DIR / f"{prefix}_{model}_seed_{seed}.csv"

            if not path.exists():
                raise FileNotFoundError(f"Missing file: {path}")

            df = pd.read_csv(path)
            frames.append(df)

    combined = pd.concat(frames, ignore_index=True)

    if len(frames) != 9:
        raise ValueError(f"Expected 9 files for {prefix}")

    print(
        f"{prefix}: {len(frames)} files combined, "
        f"{len(combined):,} rows"
    )

    return combined


def save_csv(df, filename):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / filename
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"Saved: {path}")


def main():

    print("=" * 65)
    print("FILIPINO NER ERROR ANALYSIS CONSOLIDATION")
    print("=" * 65)

    # --------------------------------------------------
    # 1. Combine all prediction and error files
    # --------------------------------------------------

    words = load_all_files("word_predictions")
    entities = load_all_files("entity_errors")
    examples = load_all_files("error_examples")
    summaries = load_all_files("error_summary")

    # --------------------------------------------------
    # 2. Validate experiment records
    # --------------------------------------------------

    expected_runs = {
        (model, seed)
        for model in MODELS
        for seed in SEEDS
    }

    for name, df in [
        ("word predictions", words),
        ("entity errors", entities),
        ("error examples", examples),
        ("error summaries", summaries),
    ]:
        actual_runs = set(
            zip(df["model"], df["seed"].astype(int))
        )

        if actual_runs != expected_runs:
            raise ValueError(
                f"Missing or unexpected experiment records in {name}"
            )

    summary_counts = summaries.groupby(
        ["model", "seed"]
    ).size()

    if not (summary_counts == 782).all():
        raise ValueError(
            "Each experiment must contain 782 example summaries."
        )

    word_counts = words.groupby(
        ["model", "seed"]
    ).size()

    if not (word_counts == 25100).all():
        raise ValueError(
            "Unexpected word prediction row count."
        )

    print("\nAll nine experiment records validated.")

    # --------------------------------------------------
    # 3. Save combined raw files
    # --------------------------------------------------

    save_csv(words, "all_word_predictions.csv")
    save_csv(entities, "all_entity_errors.csv")
    save_csv(examples, "all_error_examples.csv")
    save_csv(summaries, "all_error_summaries.csv")

    # --------------------------------------------------
    # 4. Word-level performance by model and seed
    # --------------------------------------------------

    word_performance = (
        words.groupby(["model", "seed"])
        .agg(
            total_words=("is_correct", "size"),
            correct_words=("is_correct", "sum"),
        )
        .reset_index()
    )

    word_performance["incorrect_words"] = (
        word_performance["total_words"]
        - word_performance["correct_words"]
    )

    word_performance["word_accuracy"] = (
        word_performance["correct_words"]
        / word_performance["total_words"]
    )

    save_csv(
        word_performance,
        "word_performance_by_run.csv"
    )

    # --------------------------------------------------
    # 5. Entity errors by model, seed, and entity type
    # --------------------------------------------------

    entity_counts = (
        entities.groupby(
            ["model", "seed", "entity_type", "error_type"]
        )
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )

    for column in [
        "CORRECT",
        "FALSE_POSITIVE",
        "FALSE_NEGATIVE",
    ]:
        if column not in entity_counts.columns:
            entity_counts[column] = 0

    save_csv(
        entity_counts,
        "entity_error_counts_by_run.csv"
    )

    # --------------------------------------------------
    # 6. Overall error counts by model and seed
    # --------------------------------------------------

    overall_errors = (
        entities.groupby(["model", "seed", "error_type"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )

    for column in [
        "CORRECT",
        "FALSE_POSITIVE",
        "FALSE_NEGATIVE",
    ]:
        if column not in overall_errors.columns:
            overall_errors[column] = 0

    save_csv(
        overall_errors,
        "overall_entity_errors_by_run.csv"
    )

    # --------------------------------------------------
    # 7. Mean and standard deviation across seeds
    # --------------------------------------------------

    run_metrics = overall_errors.merge(
        word_performance,
        on=["model", "seed"],
        how="inner",
    )

    metric_columns = [
        "CORRECT",
        "FALSE_POSITIVE",
        "FALSE_NEGATIVE",
        "word_accuracy",
    ]

    model_summary = (
        run_metrics.groupby("model")[metric_columns]
        .agg(["mean", "std"])
        .reset_index()
    )

    model_summary.columns = [
        "_".join(str(part) for part in column if part)
        if isinstance(column, tuple)
        else column
        for column in model_summary.columns
    ]

    save_csv(
        model_summary,
        "error_analysis_model_summary.csv"
    )

    # --------------------------------------------------
    # 8. Word-level label confusion counts
    # --------------------------------------------------

    confusion = (
        words.groupby(["model", "gold_label", "predicted_label"])
        .size()
        .reset_index(name="count")
    )

    save_csv(
        confusion,
        "word_label_confusion_counts.csv"
    )

    # --------------------------------------------------
    # 9. Final report
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("CONSOLIDATION COMPLETED")
    print("=" * 65)

    print(f"Word prediction records: {len(words):,}")
    print(f"Entity records: {len(entities):,}")
    print(f"Error example records: {len(examples):,}")
    print(f"Example summary records: {len(summaries):,}")

    print(f"\nOutput directory: {OUTPUT_DIR}")

    print("\nGenerated consolidated files:")
    for path in sorted(OUTPUT_DIR.glob("*.csv")):
        print(f" - {path.name}")


if __name__ == "__main__":
    main()
