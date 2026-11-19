
import sys
from pathlib import Path
import pandas as pd

# Make repository imports available when invoked by file path.
if not __package__:
    sys.path.insert(0, str(next(
        parent for parent in Path(__file__).resolve().parents
        if (parent / "src" / "project_paths.py").is_file()
    )))

from src.project_paths import ROOT

LOG_DIR = ROOT / "results" / "logs"
OUTPUT_DIR = ROOT / "results"

models = {
    "xlm_roberta": {
        "name": "XLM-RoBERTa",
        "trainable_parameters": 300295,
    },
    "mdeberta": {
        "name": "mDeBERTa",
        "trainable_parameters": 300295,
    },
    "sealion_modernbert": {
        "name": "SEA-LION ModernBERT",
        "trainable_parameters": 546055,
    },
}

seeds = [42, 123, 456]
records = []

for model_key, model_info in models.items():
    for seed in seeds:
        path = LOG_DIR / f"final_{model_key}_seed_{seed}.csv"

        if not path.exists():
            raise FileNotFoundError(f"Missing log: {path}")

        df = pd.read_csv(path)

        required = [
            "epoch", "train_loss", "validation_loss",
            "precision", "recall", "f1",
            "per_precision", "per_recall", "per_f1",
            "org_precision", "org_recall", "org_f1",
            "loc_precision", "loc_recall", "loc_f1",
            "training_time_seconds", "peak_gpu_memory_gb",
        ]

        missing = [col for col in required if col not in df.columns]
        if missing:
            raise ValueError(f"{path} is missing columns: {missing}")

        best = df.loc[df["f1"].idxmax()]

        records.append({
            "model": model_info["name"],
            "model_key": model_key,
            "seed": seed,
            "epochs_completed": len(df),
            "best_epoch": int(best["epoch"]),
            "best_validation_loss": best["validation_loss"],
            "precision": best["precision"],
            "recall": best["recall"],
            "f1": best["f1"],
            "per_precision": best["per_precision"],
            "per_recall": best["per_recall"],
            "per_f1": best["per_f1"],
            "org_precision": best["org_precision"],
            "org_recall": best["org_recall"],
            "org_f1": best["org_f1"],
            "loc_precision": best["loc_precision"],
            "loc_recall": best["loc_recall"],
            "loc_f1": best["loc_f1"],
            "total_training_time_seconds": df["training_time_seconds"].sum(),
            "peak_gpu_memory_gb": df["peak_gpu_memory_gb"].max(),
            "trainable_parameters": model_info["trainable_parameters"],
        })

run_summary = pd.DataFrame(records)
run_summary.to_csv(OUTPUT_DIR / "final_run_summary.csv", index=False)

# Mean and sample standard deviation (ddof=1) across the three seeds.
metrics = [
    "precision", "recall", "f1",
    "per_f1", "org_f1", "loc_f1",
    "total_training_time_seconds", "peak_gpu_memory_gb",
]

summary_records = []

for model_name, group in run_summary.groupby("model", sort=False):
    row = {"model": model_name}

    for metric in metrics:
        row[f"{metric}_mean"] = group[metric].mean()
        row[f"{metric}_sd"] = group[metric].std(ddof=1)

    row["mean_trainable_parameters"] = group["trainable_parameters"].mean()
    summary_records.append(row)

model_summary = pd.DataFrame(summary_records)
model_summary.to_csv(OUTPUT_DIR / "final_model_summary.csv", index=False)

print("\nCONSOLIDATION COMPLETED")
print("Runs consolidated:", len(run_summary))
print("\nBest validation F1 per run:")
print(run_summary[["model", "seed", "best_epoch", "f1"]].to_string(index=False))

print("\nModel-level mean validation F1 and sample SD:")
print(
    model_summary[["model", "f1_mean", "f1_sd"]]
    .to_string(index=False)
)

print("\nSaved:")
print(OUTPUT_DIR / "final_run_summary.csv")
print(OUTPUT_DIR / "final_model_summary.csv")
