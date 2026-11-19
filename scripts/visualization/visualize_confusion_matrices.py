
import sys
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import confusion_matrix

# Make repository imports available when invoked by file path.
if not __package__:
    sys.path.insert(0, str(next(
        parent for parent in Path(__file__).resolve().parents
        if (parent / "src" / "project_paths.py").is_file()
    )))

from src.project_paths import ROOT, crf_plot_input_dir

RESULTS = ROOT / "results"
OUT = RESULTS / "figures" / "confusion_matrices"

CSV_PATH = (
    RESULTS / "error_analysis"
    / "consolidated" / "all_word_predictions.csv"
)
CRF_PATH = crf_plot_input_dir("test_predictions.json") / "test_predictions.json"

SEEDS = [42, 123, 456]

LABELS = [
    "O", "B-PER", "I-PER",
    "B-ORG", "I-ORG",
    "B-LOC", "I-LOC"
]

MODELS = {
    "XLM-R": "xlm_roberta",
    "mDeBERTa": "mdeberta",
    "SEA-LION ModernBERT": "sealion_modernbert"
}

INK = "#263238"
BLUE = "#234E70"

CMAP = LinearSegmentedColormap.from_list(
    "scientific_blue",
    ["#F4F7F9", "#A7C3D0", BLUE]
)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "svg.fonttype": "none"
})


def validate_labels(gold, pred, name):
    if len(gold) != len(pred):
        raise ValueError(f"Length mismatch: {name}")

    invalid = (set(gold) | set(pred)) - set(LABELS)

    if invalid:
        raise ValueError(
            f"Invalid BIO labels in {name}: {invalid}"
        )


def load_crf():
    with CRF_PATH.open(encoding="utf-8") as file:
        records = json.load(file)

    if isinstance(records, dict):
        records = records.get(
            "predictions",
            records.get("sentences")
        )

    if not isinstance(records, list):
        raise ValueError("Invalid CRF prediction format")

    rows = []

    for example_id, record in enumerate(records):
        gold = record.get(
            "gold_tags",
            record.get("gold_labels")
        )
        pred = record.get(
            "predicted_tags",
            record.get("predicted_labels")
        )
        words = record.get("tokens")

        if gold is None or pred is None:
            raise ValueError(
                f"Missing CRF labels: example {example_id}"
            )

        validate_labels(gold, pred, "CRF")

        if words is not None and len(words) != len(gold):
            raise ValueError(
                f"CRF token mismatch: example {example_id}"
            )

        for position, (g, p) in enumerate(zip(gold, pred)):
            rows.append({
                "example_id": example_id,
                "word_position": position,
                "word": (
                    words[position]
                    if words is not None
                    else None
                ),
                "gold_label": g,
                "predicted_label": p
            })

    return pd.DataFrame(rows)


def save_figure(fig, folder, filename):
    folder.mkdir(parents=True, exist_ok=True)

    for ext in ["png", "pdf", "svg"]:
        fig.savefig(
            folder / f"{filename}.{ext}",
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.15
        )

    plt.close(fig)
    print(f"Saved: {folder.relative_to(OUT)}/{filename}")


def plot_matrix(matrix, title, folder, filename, normalized):
    if normalized:
        row_sums = matrix.sum(axis=1, keepdims=True)

        values = np.divide(
            matrix,
            row_sums,
            out=np.zeros_like(matrix, dtype=float),
            where=row_sums != 0
        ) * 100

        maximum = 100
    else:
        values = matrix.copy()
        np.fill_diagonal(values, 0)
        maximum = max(1, values.max())

    fig, ax = plt.subplots(figsize=(7.5, 6.5))

    im = ax.imshow(
        values,
        cmap=CMAP,
        vmin=0,
        vmax=maximum,
        aspect="equal"
    )

    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            value = values[i, j]

            if not normalized and value == 0:
                continue

            label = (
                f"{value:.1f}"
                if normalized
                else str(int(value))
            )

            ax.text(
                j, i, label,
                ha="center",
                va="center",
                fontsize=9,
                color=(
                    "white"
                    if value > maximum * 0.6
                    else INK
                )
            )

    ax.set_xticks(range(len(LABELS)))
    ax.set_yticks(range(len(LABELS)))

    ax.set_xticklabels(
        LABELS,
        rotation=45,
        ha="right"
    )
    ax.set_yticklabels(LABELS)

    ax.set_xlabel("Predicted BIO label", labelpad=10)
    ax.set_ylabel("Gold BIO label", labelpad=10)

    ax.set_title(
        title,
        fontweight="bold",
        pad=16
    )

    ax.tick_params(length=0)

    fig.subplots_adjust(
        left=0.15,
        right=0.84,
        bottom=0.17,
        top=0.88
    )

    cbar_ax = fig.add_axes([0.87, 0.19, 0.025, 0.65])
    cbar = fig.colorbar(im, cax=cbar_ax)

    cbar.set_label(
        "Row-normalized percentage (%)"
        if normalized
        else "Misclassified word count"
    )

    save_figure(fig, folder, filename)


def generate_figures(matrix, model_name, folder):
    plot_matrix(
        matrix,
        f"{model_name}: BIO Confusion Matrix",
        folder,
        "confusion_matrix",
        normalized=True
    )

    plot_matrix(
        matrix,
        f"{model_name}: BIO Misclassification Counts",
        folder,
        "misclassification_counts",
        normalized=False
    )


def validate_alignment(frame, reference, name):
    if frame.duplicated(
        ["example_id", "word_position"]
    ).any():
        raise ValueError(
            f"Duplicate word positions: {name}"
        )

    if not frame[
        ["example_id", "word_position"]
    ].equals(
        reference[["example_id", "word_position"]]
    ):
        raise ValueError(
            f"Word position mismatch: {name}"
        )

    if not np.array_equal(
        frame["gold_label"].to_numpy(),
        reference["gold_label"].to_numpy()
    ):
        raise ValueError(
            f"Gold label mismatch: {name}"
        )

    if reference["word"].notna().all():
        if not np.array_equal(
            frame["word"].astype(str).to_numpy(),
            reference["word"].astype(str).to_numpy()
        ):
            raise ValueError(
                f"Word token mismatch: {name}"
            )


crf = load_crf()

reference = crf.sort_values(
    ["example_id", "word_position"]
).reset_index(drop=True)

print(
    f"CRF: {len(reference):,} words, "
    f"{reference['example_id'].nunique()} sentences"
)

if reference.duplicated(
    ["example_id", "word_position"]
).any():
    raise ValueError("Duplicate CRF word positions")

crf_matrix = confusion_matrix(
    reference["gold_label"],
    reference["predicted_label"],
    labels=LABELS
)

generate_figures(
    crf_matrix,
    "CRF",
    OUT / "crf"
)


encoder_data = pd.read_csv(
    CSV_PATH,
    keep_default_na=False
)

required = {
    "model", "seed", "example_id",
    "word_position", "word",
    "gold_label", "predicted_label"
}

missing = required - set(encoder_data.columns)

if missing:
    raise ValueError(
        f"Missing CSV columns: {missing}"
    )

encoder_data["seed"] = pd.to_numeric(
    encoder_data["seed"],
    errors="raise"
)

for model_name, model_key in MODELS.items():
    for seed in SEEDS:
        frame = encoder_data.loc[
            (encoder_data["model"] == model_key)
            & (encoder_data["seed"] == seed)
        ].copy()

        if frame.empty:
            raise ValueError(
                f"No predictions: {model_name}, seed {seed}"
            )

        frame = frame.sort_values(
            ["example_id", "word_position"]
        ).reset_index(drop=True)

        validate_labels(
            frame["gold_label"].tolist(),
            frame["predicted_label"].tolist(),
            f"{model_name}, seed {seed}"
        )

        validate_alignment(
            frame,
            reference,
            f"{model_name}, seed {seed}"
        )

        matrix = confusion_matrix(
            frame["gold_label"],
            frame["predicted_label"],
            labels=LABELS
        )

        folder = OUT / model_key / f"seed_{seed}"

        generate_figures(
            matrix,
            f"{model_name} (Seed {seed})",
            folder
        )

        print(
            f"{model_name}, seed {seed}: "
            f"{len(frame):,} words, "
            f"{frame['example_id'].nunique()} sentences"
        )

print(f"\nFigures saved to: {OUT}")
print("Individual confusion matrices: PASS")
