
import sys
from pathlib import Path
from collections import Counter
import csv
import json

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

# Make repository imports available when invoked by file path.
if not __package__:
    sys.path.insert(0, str(next(
        parent for parent in Path(__file__).resolve().parents
        if (parent / "src" / "project_paths.py").is_file()
    )))

from src.project_paths import ROOT, crf_plot_input_dir

results_dir = crf_plot_input_dir(
    "test_metrics.json",
    "crf_best_config.json",
    "test_error_taxonomy.json",
    "test_classified_errors.json",
    "crf_tuning_results.csv",
)
figures_dir = ROOT / "results" / "figures" / "crf"
figures_dir.mkdir(parents=True, exist_ok=True)

BLUE = "#234E70"
TEAL = "#248277"
OCHRE = "#D18B47"
RED = "#B85C63"
SLATE = "#777A89"
INK = "#263238"
GRID = "#E5E9ED"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "axes.edgecolor": GRID,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.linewidth": 0.8,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none"
})


def load_json(filename):
    with open(results_dir / filename, encoding="utf-8") as file:
        return json.load(file)


def style_axes(ax, grid_axis="y"):
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)

    ax.grid(
        axis=grid_axis,
        color=GRID,
        linewidth=0.7,
        alpha=0.8
    )
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=7)


def save_figure(fig, filename):
    for extension in ["png", "pdf", "svg"]:
        fig.savefig(
            figures_dir / f"{filename}.{extension}",
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.15
        )

    plt.close(fig)
    print(f"Saved: {filename}")


test_metrics = load_json("test_metrics.json")
best_config = load_json("crf_best_config.json")
taxonomy = load_json("test_error_taxonomy.json")
classified_errors = load_json("test_classified_errors.json")

with open(
    results_dir / "crf_tuning_results.csv",
    newline="",
    encoding="utf-8"
) as file:
    tuning = list(csv.DictReader(file))

entities = ["PER", "ORG", "LOC"]
x = np.arange(len(entities))


# Figure 1: Entity-level test performance
metrics = ["precision", "recall", "f1-score"]
labels = ["Precision", "Recall", "F1-score"]
palette = [BLUE, TEAL, OCHRE]
width = 0.23

fig, ax = plt.subplots(figsize=(7.2, 4.5))

for i, (metric, label, color) in enumerate(
    zip(metrics, labels, palette)
):
    values = [
        test_metrics["per_entity"][entity][metric] * 100
        for entity in entities
    ]

    bars = ax.bar(
        x + (i - 1) * width,
        values,
        width=width,
        label=label,
        color=color,
        edgecolor="white",
        linewidth=0.6
    )

    ax.bar_label(
        bars,
        fmt="%.1f",
        padding=3,
        fontsize=8
    )

ax.set_xticks(x, entities)
ax.set_ylim(0, 105)
ax.set_yticks(np.arange(0, 101, 20))
ax.set_ylabel("Entity-level score (%)")
ax.set_title(
    "CRF Performance Across Entity Types",
    loc="left",
    fontweight="bold",
    pad=15
)
ax.legend(
    frameon=False,
    ncol=3,
    loc="upper center",
    bbox_to_anchor=(0.5, -0.12)
)

style_axes(ax)
fig.subplots_adjust(bottom=0.2)
save_figure(fig, "01_entity_performance")


# Figure 2: Regularization search heatmap
c1_values = sorted({float(row["c1"]) for row in tuning})
c2_values = sorted({float(row["c2"]) for row in tuning})

matrix = np.full(
    (len(c1_values), len(c2_values)),
    np.nan
)

for row in tuning:
    i = c1_values.index(float(row["c1"]))
    j = c2_values.index(float(row["c2"]))
    matrix[i, j] = float(row["f1"]) * 100

cmap = LinearSegmentedColormap.from_list(
    "scientific_blue",
    ["#F0F5F8", "#A3BFCE", BLUE]
)

fig, ax = plt.subplots(figsize=(6.3, 4.7))

im = ax.imshow(
    matrix,
    cmap=cmap,
    vmin=np.floor(np.nanmin(matrix)),
    vmax=np.ceil(np.nanmax(matrix)),
    aspect="auto"
)

for i in range(len(c1_values)):
    for j in range(len(c2_values)):
        ax.text(
            j,
            i,
            f"{matrix[i, j]:.2f}",
            ha="center",
            va="center",
            fontsize=11,
            fontweight="normal",
            color=INK
        )

best = best_config["best_config"]
best_i = c1_values.index(float(best["c1"]))
best_j = c2_values.index(float(best["c2"]))

ax.add_patch(
    Rectangle(
        (best_j - 0.5, best_i - 0.5),
        1,
        1,
        fill=False,
        edgecolor=OCHRE,
        linewidth=3
    )
)

ax.set_xticks(range(len(c2_values)), c2_values)
ax.set_yticks(range(len(c1_values)), c1_values)
ax.set_xlabel("L2 regularization (c2)")
ax.set_ylabel("L1 regularization (c1)")
ax.set_title(
    "CRF Regularization Search",
    loc="left",
    fontweight="bold",
    pad=15
)

cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.04)
cbar.set_label("Validation entity F1 (%)")
cbar.outline.set_visible(False)

save_figure(fig, "02_hyperparameter_heatmap")


# Figure 3: Error taxonomy
categories = [
    ("Missed entity", "missed", RED),
    ("Spurious entity", "spurious", OCHRE),
    ("Boundary error", "boundary_error", BLUE),
    ("Type error", "type_error", SLATE)
]

values = [
    taxonomy["counts"].get(key, 0)
    for _, key, _ in categories
]

total = sum(values)
assert total == 372, f"Unexpected error count: {total}"

fig, ax = plt.subplots(figsize=(7.2, 4.3))
y = np.arange(len(categories))

bars = ax.barh(
    y,
    values,
    color=[color for _, _, color in categories],
    height=0.58
)

ax.set_yticks(
    y,
    [label for label, _, _ in categories]
)
ax.invert_yaxis()
ax.set_xlim(0, max(values) * 1.35)
ax.set_xlabel("Number of classified error events")
ax.set_title(
    "Distribution of CRF Error Categories",
    loc="left",
    fontweight="bold",
    pad=15
)

for bar, value in zip(bars, values):
    ax.text(
        value + 3,
        bar.get_y() + bar.get_height() / 2,
        f"{value} ({value / total * 100:.1f}%)",
        va="center",
        fontsize=9
    )

style_axes(ax, grid_axis="x")
save_figure(fig, "03_error_distribution")


# Figure 4: Exact-span entity-type misclassifications
confusion = np.zeros((3, 3), dtype=int)
entity_index = {
    entity: i for i, entity in enumerate(entities)
}

for record in classified_errors:
    for error in record["errors"]:
        if error["category"] != "type_error":
            continue

        gold = error["gold"]["type"]
        predicted = error["predicted"]["type"]

        confusion[
            entity_index[gold],
            entity_index[predicted]
        ] += 1

assert confusion.sum() == 15

confusion_cmap = LinearSegmentedColormap.from_list(
    "confusion",
    ["#F5F7F9", "#A8C4D0", BLUE]
)

fig, ax = plt.subplots(figsize=(5.8, 4.8))

im = ax.imshow(
    confusion,
    cmap=confusion_cmap,
    vmin=0,
    vmax=max(1, confusion.max())
)

for i in range(3):
    for j in range(3):
        ax.text(
            j,
            i,
            str(confusion[i, j]),
            ha="center",
            va="center",
            fontsize=12,
            fontweight="bold",
            color="white" if confusion[i, j] >= 4 else INK
        )

ax.set_xticks(range(3), entities)
ax.set_yticks(range(3), entities)
ax.set_xlabel("Predicted entity type")
ax.set_ylabel("Gold entity type")
ax.set_title(
    "CRF Entity-Type Misclassification Patterns",
    loc="left",
    fontweight="bold",
    pad=15
)

cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.04)
cbar.set_label("Misclassification count")
cbar.outline.set_visible(False)

save_figure(fig, "04_type_confusion_heatmap")


# Figure 5: Unmatched missed and spurious entities
missed = Counter()
spurious = Counter()

for record in classified_errors:
    for error in record["errors"]:
        if error["category"] == "missed":
            missed[error["gold"]["type"]] += 1

        elif error["category"] == "spurious":
            spurious[error["predicted"]["type"]] += 1

fig, ax = plt.subplots(figsize=(7, 4.4))
width = 0.32

bars1 = ax.bar(
    x - width / 2,
    [missed[entity] for entity in entities],
    width,
    label="Missed",
    color=RED
)

bars2 = ax.bar(
    x + width / 2,
    [spurious[entity] for entity in entities],
    width,
    label="Spurious",
    color=BLUE
)

ax.bar_label(bars1, padding=3, fontsize=9)
ax.bar_label(bars2, padding=3, fontsize=9)

ax.set_xticks(x, entities)
ax.set_ylim(
    0,
    max(
        max(missed.values()),
        max(spurious.values())
    ) * 1.2
)
ax.set_ylabel("Unmatched entity count")
ax.set_title(
    "Unmatched Errors by Entity Type",
    loc="left",
    fontweight="bold",
    pad=15
)
ax.legend(frameon=False, ncol=2)

style_axes(ax)
save_figure(fig, "05_missed_vs_spurious")


# Figure 6: Compact validation vs test comparison
validation_f1 = float(best["f1"]) * 100
test_f1 = float(test_metrics["f1"]) * 100
difference = test_f1 - validation_f1

fig, ax = plt.subplots(figsize=(7, 2.7))

ax.hlines(
    y=0,
    xmin=min(validation_f1, test_f1),
    xmax=max(validation_f1, test_f1),
    color=SLATE,
    linewidth=2.5,
    zorder=1
)

ax.scatter(
    validation_f1,
    0,
    s=150,
    color=BLUE,
    marker="o",
    label="Validation",
    zorder=3
)

ax.scatter(
    test_f1,
    0,
    s=150,
    color=TEAL,
    marker="D",
    label="Test",
    zorder=3
)

ax.annotate(
    f"{validation_f1:.2f}%",
    (validation_f1, 0),
    xytext=(0, 14),
    textcoords="offset points",
    ha="center",
    fontsize=10,
    fontweight="bold",
    color=BLUE
)

ax.annotate(
    f"{test_f1:.2f}%",
    (test_f1, 0),
    xytext=(0, -25),
    textcoords="offset points",
    ha="center",
    fontsize=10,
    fontweight="bold",
    color=TEAL
)

ax.set_xlim(
    min(validation_f1, test_f1) - 3,
    max(validation_f1, test_f1) + 3
)
ax.set_ylim(-0.7, 0.7)
ax.set_yticks([])
ax.set_xlabel("Strict IOB2 entity F1 (%)")
ax.set_title(
    "Tuned CRF: Validation vs Test",
    loc="left",
    fontweight="bold",
    pad=15
)

ax.text(
    0.5,
    0.05,
    f"Test − Validation: {difference:+.2f} percentage points",
    transform=ax.transAxes,
    ha="center",
    fontsize=9,
    color=SLATE
)

ax.legend(
    frameon=False,
    loc="upper right",
    ncol=2
)

for spine in ax.spines.values():
    spine.set_visible(False)

ax.grid(axis="x", color=GRID, linewidth=0.7)
ax.set_axisbelow(True)

save_figure(fig, "06_validation_vs_test")


# Export manuscript-ready figure captions
captions = [
    (
        "Figure 1. Entity-level precision, recall, and F1-score "
        "of the tuned CRF baseline on the Filipino NER test set."
    ),
    (
        "Figure 2. Validation entity-level F1-score across nine "
        "L1 and L2 regularization configurations. The outlined "
        "cell indicates the selected configuration."
    ),
    (
        "Figure 3. Distribution of CRF prediction errors under "
        "a mutually exclusive greedy span-matching taxonomy "
        "(372 classified error events)."
    ),
    (
        "Figure 4. Entity-type misclassification counts for "
        "exact-span predictions with incorrect entity labels "
        "(15 type errors). Correct predictions and other error "
        "categories are excluded."
    ),
    (
        "Figure 5. Distribution of unmatched missed and "
        "spurious entities across PER, ORG, and LOC categories."
    ),
    (
        "Figure 6. Comparison of strict IOB2 entity-level "
        "F1-score between validation and test sets for the "
        "selected CRF model."
    )
]

caption_path = figures_dir / "figure_captions.txt"

with open(caption_path, "w", encoding="utf-8") as file:
    file.write("\n\n".join(captions))

print(f"\nFigures saved to: {figures_dir}")
print(f"Captions saved to: {caption_path}")
print("Publication-quality CRF visualizations: PASS")
