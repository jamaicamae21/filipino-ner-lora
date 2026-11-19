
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

# --------------------------------------------------
# 1. Load verified test results
# --------------------------------------------------

input_path = ROOT / "results" / "final_test_run_summary.csv"
output_dir = ROOT / "results"

df = pd.read_csv(input_path)

expected_models = [
    "xlm_roberta",
    "mdeberta",
    "sealion_modernbert"
]
expected_seeds = [42, 123, 456]

# Validate all nine runs
assert len(df) == 9, f"Expected 9 runs, found {len(df)}"
assert df.duplicated(["model", "seed"]).sum() == 0
assert set(df["model"]) == set(expected_models)
assert set(df["seed"]) == set(expected_seeds)

print("Input validation passed: 9 unique model-seed runs.")

# --------------------------------------------------
# 2. Metrics to summarize
# --------------------------------------------------

metrics = [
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
    "evaluation_time_seconds"
]

# --------------------------------------------------
# 3. Calculate mean and sample standard deviation
# --------------------------------------------------

summary = df.groupby("model")[metrics].agg(["mean", "std"])

# Flatten column names
summary.columns = [
    f"{metric}_{stat}"
    for metric, stat in summary.columns
]

summary = summary.reset_index()

# Add model labels
model_names = {
    "xlm_roberta": "XLM-RoBERTa",
    "mdeberta": "mDeBERTa",
    "sealion_modernbert": "SEA-LION ModernBERT"
}

summary["model_name"] = summary["model"].map(model_names)

# Put model names first
columns = ["model", "model_name"] + [
    col for col in summary.columns
    if col not in ["model", "model_name"]
]
summary = summary[columns]

# Save full-precision summary
output_path = output_dir / "final_test_model_summary.csv"
summary.to_csv(output_path, index=False, float_format="%.10f")

# --------------------------------------------------
# 4. Print readable report
# --------------------------------------------------

print("\n" + "=" * 75)
print("FINAL TEST PERFORMANCE SUMMARY (MEAN ± SAMPLE SD)")
print("=" * 75)

for _, row in summary.iterrows():
    print(f"\n{row['model_name']}")

    for metric in metrics:
        mean = row[f"{metric}_mean"]
        sd = row[f"{metric}_std"]

        if metric == "evaluation_time_seconds":
            print(f"  {metric}: {mean:.4f} ± {sd:.4f} seconds")
        else:
            print(f"  {metric}: {mean:.6f} ± {sd:.6f}")

# --------------------------------------------------
# 5. Save run-level results with readable model names
# --------------------------------------------------

run_summary = df.copy()
run_summary["model_name"] = run_summary["model"].map(model_names)

run_output = output_dir / "final_test_run_summary_readable.csv"
run_summary.to_csv(run_output, index=False, float_format="%.10f")

print("\n" + "=" * 75)
print("SUMMARY GENERATION COMPLETED")
print("=" * 75)
print(f"Model summary: {output_path}")
print(f"Run-level copy: {run_output}")
print(f"Models: {df['model'].nunique()}")
print(f"Runs: {len(df)}")
print("Standard deviation: sample SD (ddof=1)")
