
from datasets import load_from_disk
from datasets.features import features
from pathlib import Path

# Compatibility for legacy dataset metadata
features._FEATURE_TYPES["List"] = features.Sequence

ROOT = Path(__file__).resolve().parents[1]

DATASETS = {
    "XLM-RoBERTa": ROOT / "data" / "processed" / "xlm_roberta",
    "mDeBERTa": ROOT / "data" / "processed" / "mdeberta",
    "SEA-LION ModernBERT": ROOT / "data" / "processed" / "sealion_modernbert",
}

for model_name, dataset_path in DATASETS.items():
    print("\n" + "=" * 60)
    print(model_name)
    print("=" * 60)

    dataset = load_from_disk(str(dataset_path))

    for split_name in ["train", "validation", "test"]:
        split = dataset[split_name]

        print(f"\n{split_name}:")
        print("Number of examples:", len(split))
        print("Columns:", split.column_names)
        print("Features:", split.features)

        if len(split) > 0:
            sample = split[0]
            print("Sample input_ids length:", len(sample["input_ids"]))
            print("Sample labels length:", len(sample["labels"]))
