
import sys
from pathlib import Path
import csv
import json

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# Make repository imports available when invoked by file path.
if not __package__:
    sys.path.insert(0, str(next(
        parent for parent in Path(__file__).resolve().parents
        if (parent / "src" / "project_paths.py").is_file()
    )))

from src.project_paths import ROOT, crf_plot_input_dir

RESULTS = ROOT / "results"
CRF_INPUTS = crf_plot_input_dir("test_metrics.json", "test_error_summary.json")
OUT = RESULTS / "figures" / "four_model_comparison"
OUT.mkdir(parents=True, exist_ok=True)

KEYS = ["crf", "xlm_roberta", "mdeberta", "sealion_modernbert"]
NAMES = ["CRF", "XLM-R", "mDeBERTa", "SEA-LION ModernBERT"]
COLORS = ["#777A89", "#234E70", "#248277", "#D18B47"]

INK = "#263238"
GRID = "#E5E9ED"
ENTITIES = ["PER", "ORG", "LOC"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def read_json(path):
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def style(ax, axis="y"):
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)

    ax.grid(axis=axis, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=7)


def model_legend(fig, y=0.035):
    handles = [
        Patch(facecolor=color, label=name)
        for color, name in zip(COLORS, NAMES)
    ]

    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.5, y),
        frameon=False,
        fontsize=9,
        columnspacing=1.5,
        handlelength=1.6
    )


def save(fig, name, bottom=0.12, top=0.88):
    fig.subplots_adjust(
        left=0.10,
        right=0.97,
        bottom=bottom,
        top=top
    )

    for extension in ["png", "pdf", "svg"]:
        fig.savefig(
            OUT / f"{name}.{extension}",
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.18
        )

    plt.close(fig)
    print(f"Saved: {name}")


summary = read_csv(
    RESULTS / "final_test_model_summary.csv"
)

runs = read_csv(
    RESULTS / "final_test_run_summary.csv"
)

crf = read_json(
    CRF_INPUTS / "test_metrics.json"
)

by_model = {
    row["model"]: row
    for row in summary
}

for key in KEYS[1:]:
    if key not in by_model:
        raise ValueError(f"Missing final test results for {key}")


# Figure 1: Overall test performance
metric_keys = ["precision", "recall", "f1"]
metric_labels = ["Precision", "Recall", "F1-score"]

performance = np.array(
    [[float(crf[m]) for m in metric_keys]]
    + [
        [
            float(by_model[key][f"{metric}_mean"])
            for metric in metric_keys
        ]
        for key in KEYS[1:]
    ]
) * 100

fig, ax = plt.subplots(figsize=(9.6, 5.0))

x = np.arange(len(metric_labels))
width = 0.19

for i, (name, color) in enumerate(zip(NAMES, COLORS)):
    bars = ax.bar(
        x + (i - 1.5) * width,
        performance[i],
        width,
        color=color,
        label=name
    )

    ax.bar_label(
        bars,
        fmt="%.1f",
        padding=3,
        fontsize=8
    )

ax.set_xticks(x, metric_labels)
ax.set_ylim(0, 105)
ax.set_yticks(np.arange(0, 101, 20))
ax.set_ylabel("Strict entity-level score (%)")
ax.set_title(
    "Overall Test Performance Across Four Models",
    loc="left",
    fontweight="bold",
    pad=15
)

style(ax)
model_legend(fig)
save(fig, "01_overall_test_performance", bottom=0.17)


# Figure 2: Per-entity F1 comparison
entity_f1 = np.array(
    [
        [
            float(crf["per_entity"][entity]["f1-score"])
            for entity in ENTITIES
        ]
    ]
    + [
        [
            float(
                by_model[key][f"{entity.lower()}_f1_mean"]
            )
            for entity in ENTITIES
        ]
        for key in KEYS[1:]
    ]
) * 100

fig, ax = plt.subplots(figsize=(9.6, 5.0))

x = np.arange(len(ENTITIES))

for i, color in enumerate(COLORS):
    bars = ax.bar(
        x + (i - 1.5) * width,
        entity_f1[i],
        width,
        color=color
    )

    ax.bar_label(
        bars,
        fmt="%.1f",
        padding=3,
        fontsize=8
    )

ax.set_xticks(x, ENTITIES)
ax.set_ylim(0, 105)
ax.set_yticks(np.arange(0, 101, 20))
ax.set_ylabel("Entity-level F1 (%)")
ax.set_title(
    "Test F1 Across Named Entity Categories",
    loc="left",
    fontweight="bold",
    pad=15
)

style(ax)
model_legend(fig)
save(fig, "02_entity_f1_comparison", bottom=0.17)


# Figure 3: Encoder performance across random seeds
fig, ax = plt.subplots(figsize=(8.8, 4.9))

for i, key in enumerate(KEYS[1:]):
    scores = np.array([
        float(row["f1"]) * 100
        for row in runs
        if row["model"] == key
    ])

    if len(scores) < 2:
        raise ValueError(
            f"At least two runs needed for {key}"
        )

    offsets = np.linspace(
        -0.09,
        0.09,
        len(scores)
    )

    ax.scatter(
        i + offsets,
        scores,
        s=55,
        color=COLORS[i + 1],
        zorder=3
    )

    ax.errorbar(
        i,
        scores.mean(),
        yerr=scores.std(ddof=1),
        fmt="D",
        color=INK,
        capsize=5,
        markersize=6,
        zorder=4
    )

ax.set_xticks(range(3), NAMES[1:])
ax.set_ylim(83, 90)
ax.set_ylabel("Strict entity-level F1 (%)")
ax.set_title(
    "Encoder Test Performance Across Three Seeds",
    loc="left",
    fontweight="bold",
    pad=15
)

style(ax)

fig.text(
    0.5,
    0.045,
    "Colored dots: individual runs     ◆ Mean ± sample standard deviation",
    ha="center",
    fontsize=9,
    color=INK
)

save(
    fig,
    "03_encoder_seed_stability",
    bottom=0.18
)


# Figure 4: Entity-level prediction outcomes
error_summary = read_json(
    CRF_INPUTS / "test_error_summary.json"
)

# Verified CRF counts from exact-match error analysis
crf_counts = [1325, 192, 254]

gold_entities = sum(
    int(crf["per_entity"][entity]["support"])
    for entity in ENTITIES
)

if gold_entities != 1579:
    raise ValueError(
        "Unexpected gold entity count; verify the CRF test split"
    )

outcome_keys = [
    "true_positives",
    "false_positives",
    "false_negatives"
]

outcomes = np.array(
    [crf_counts]
    + [
        [
            np.mean([
                float(row[metric])
                for row in runs
                if row["model"] == key
            ])
            for metric in outcome_keys
        ]
        for key in KEYS[1:]
    ]
)

fig, ax = plt.subplots(figsize=(9.6, 5.0))

x = np.arange(len(outcome_keys))

for i, color in enumerate(COLORS):
    bars = ax.bar(
        x + (i - 1.5) * width,
        outcomes[i],
        width,
        color=color
    )

    ax.bar_label(
        bars,
        labels=[
            f"{value:,.0f}"
            for value in outcomes[i]
        ],
        padding=3,
        fontsize=8
    )

ax.set_xticks(
    x,
    ["True positives", "False positives", "False negatives"]
)

ax.set_ylim(0, outcomes.max() * 1.14)
ax.set_ylabel("Exact-match entity count")
ax.set_title(
    "Entity-Level Prediction Outcomes",
    loc="left",
    fontweight="bold",
    pad=15
)

style(ax)
model_legend(fig)
save(fig, "04_entity_outcomes", bottom=0.17)


# Figure 5: Encoder evaluation time
seconds = np.array([
    float(
        by_model[key]["evaluation_time_seconds_mean"]
    )
    for key in KEYS[1:]
])

fig, ax = plt.subplots(figsize=(9.0, 4.7))

bars = ax.barh(
    NAMES[1:],
    seconds,
    color=COLORS[1:],
    height=0.56
)

ax.invert_yaxis()
ax.set_xlim(0, seconds.max() * 1.30)

for bar, value in zip(bars, seconds):
    ax.text(
        value + seconds.max() * 0.025,
        bar.get_y() + bar.get_height() / 2,
        f"{value:.2f} s",
        va="center",
        fontsize=9
    )

ax.set_xlabel("Reported evaluation time (seconds)")
ax.set_title(
    "Encoder Test Evaluation Time",
    loc="left",
    fontweight="bold",
    pad=15
)

style(ax, axis="x")

save(
    fig,
    "05_encoder_evaluation_time",
    bottom=0.15,
    top=0.86
)

print(f"\nFigures saved to: {OUT}")
print("Four-model comparative visualizations: PASS")
