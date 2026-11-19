
from collections import Counter
import sys
from pathlib import Path
import pickle

from datasets import load_dataset

from importlib.util import module_from_spec, spec_from_file_location

# Make repository imports available when invoked by file path.
if not __package__:
    sys.path.insert(0, str(next(
        parent for parent in Path(__file__).resolve().parents
        if (parent / "src" / "project_paths.py").is_file()
    )))

from src.project_paths import ROOT

# Import the existing feature extraction script
script_dir = Path(__file__).resolve().parent
feature_path = script_dir / "crf_features.py"

spec = spec_from_file_location("crf_features", feature_path)
feature_module = module_from_spec(spec)
spec.loader.exec_module(feature_module)

sentence2features = feature_module.sentence2features
sentence2labels = feature_module.sentence2labels

# Load the original word-level dataset
dataset = load_dataset("ljvmiranda921/tlunified-ner")

label_names = dataset["train"].features["ner_tags"].feature.names

output_dir = ROOT / "data" / "processed" / "crf"
output_dir.mkdir(parents=True, exist_ok=True)

for split_name in ["train", "validation", "test"]:
    split = dataset[split_name]

    X = []
    y = []

    for example in split:
        tokens = example["tokens"]
        tag_ids = example["ner_tags"]

        assert len(tokens) == len(tag_ids)

        features = sentence2features(tokens)
        labels = sentence2labels(tag_ids, label_names)

        assert len(features) == len(labels)

        X.append(features)
        y.append(labels)

    output_path = output_dir / f"{split_name}.pkl"

    with open(output_path, "wb") as file:
        pickle.dump(
            {"X": X, "y": y},
            file,
            protocol=pickle.HIGHEST_PROTOCOL
        )

    counts = Counter(
        label
        for sequence in y
        for label in sequence
    )

    print(f"\nSplit: {split_name}")
    print(f"Sentences: {len(X)}")
    print(f"Tokens: {sum(len(seq) for seq in y)}")
    print(f"Label distribution: {dict(counts)}")
    print(f"Saved: {output_path}")

print("\nCRF dataset preparation: PASS")
