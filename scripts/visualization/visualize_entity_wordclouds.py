
import sys
from pathlib import Path
from collections import Counter
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from datasets import load_dataset
from wordcloud import WordCloud

# Make repository imports available when invoked by file path.
if not __package__:
    sys.path.insert(0, str(next(
        parent for parent in Path(__file__).resolve().parents
        if (parent / "src" / "project_paths.py").is_file()
    )))

from src.project_paths import ROOT

OUT = ROOT / "results" / "figures" / "wordclouds"
OUT.mkdir(parents=True, exist_ok=True)

DATASET_NAME = "ljvmiranda921/tlunified-ner"
SPLIT = "train"

ENTITY_TYPES = ["PER", "ORG", "LOC"]

COLORS = {
    "PER": "#234E70",
    "ORG": "#248277",
    "LOC": "#D18B47"
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 14,
    "text.color": "#263238",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "svg.fonttype": "none"
})


def save_figure(fig, filename):
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(
            OUT / f"{filename}.{ext}",
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.15
        )

    plt.close(fig)
    print(f"Saved: {filename}")


def normalize_entity(text):
    text = re.sub(r"\s+", " ", text)
    return text.strip(" \t\n\r.,;:!?\"'()[]{}")


def extract_entities(tokens, tags):
    entities = []
    current_words = []
    current_type = None

    def flush():
        nonlocal current_words, current_type

        if current_words and current_type in ENTITY_TYPES:
            entity = normalize_entity(
                " ".join(current_words)
            )

            if entity:
                entities.append((current_type, entity))

        current_words = []
        current_type = None

    for token, tag in zip(tokens, tags):
        if tag == "O":
            flush()
            continue

        if "-" not in tag:
            flush()
            continue

        prefix, entity_type = tag.split("-", 1)

        if entity_type not in ENTITY_TYPES:
            flush()
            continue

        if prefix == "B":
            flush()
            current_words = [str(token)]
            current_type = entity_type

        elif prefix == "I":
            if current_type == entity_type:
                current_words.append(str(token))
            else:
                flush()
                current_words = [str(token)]
                current_type = entity_type

        else:
            flush()

    flush()
    return entities


def load_ner_dataset():
    dataset = load_dataset(
        DATASET_NAME,
        split=SPLIT
    )

    print("Dataset columns:", dataset.column_names)
    print("Number of examples:", len(dataset))

    token_column = next(
        (
            col for col in ["tokens", "words"]
            if col in dataset.column_names
        ),
        None
    )

    tag_column = next(
        (
            col for col in ["ner_tags", "tags", "labels"]
            if col in dataset.column_names
        ),
        None
    )

    if token_column is None or tag_column is None:
        raise ValueError(
            "Could not identify token/tag columns. "
            "Check dataset.column_names."
        )

    tag_feature = dataset.features[tag_column]

    if (
        hasattr(tag_feature, "feature")
        and hasattr(tag_feature.feature, "names")
    ):
        label_names = tag_feature.feature.names
    else:
        label_names = None

    return dataset, token_column, tag_column, label_names


dataset, token_col, tag_col, label_names = load_ner_dataset()

frequencies = {
    entity_type: Counter()
    for entity_type in ENTITY_TYPES
}

for example in dataset:
    tokens = example[token_col]
    tags = example[tag_col]

    if label_names is not None:
        tags = [
            label_names[int(tag)]
            if isinstance(tag, (int, np.integer))
            else str(tag)
            for tag in tags
        ]
    else:
        tags = [str(tag) for tag in tags]

    if len(tokens) != len(tags):
        raise ValueError(
            "Token/tag sequence length mismatch"
        )

    entities = extract_entities(tokens, tags)

    for entity_type, entity in entities:
        frequencies[entity_type][entity] += 1


for entity_type in ENTITY_TYPES:
    print(
        f"{entity_type}: "
        f"{sum(frequencies[entity_type].values()):,} mentions, "
        f"{len(frequencies[entity_type]):,} unique entities"
    )


def make_wordcloud(entity_type):
    counts = frequencies[entity_type]

    if not counts:
        raise ValueError(
            f"No entities found for {entity_type}"
        )

    cloud = WordCloud(
        width=1400,
        height=1000,
        background_color="white",
        max_words=100,
        prefer_horizontal=0.85,
        collocations=False,
        random_state=42,
        margin=5,
        colormap={
            "PER": "Blues",
            "ORG": "Greens",
            "LOC": "YlOrBr"
        }[entity_type]
    )

    return cloud.generate_from_frequencies(counts)


clouds = {
    entity_type: make_wordcloud(entity_type)
    for entity_type in ENTITY_TYPES
}


# Figure 16: Combined word clouds
fig, axes = plt.subplots(
    1, 3,
    figsize=(16, 5.5)
)

for ax, entity_type in zip(axes, ENTITY_TYPES):
    ax.imshow(
        clouds[entity_type],
        interpolation="bilinear"
    )

    ax.set_title(
        {
            "PER": "Person (PER)",
            "ORG": "Organization (ORG)",
            "LOC": "Location (LOC)"
        }[entity_type],
        fontweight="bold",
        pad=12
    )

    ax.axis("off")

fig.suptitle(
    "Most Frequent Named Entities in Filipino NER",
    fontsize=17,
    fontweight="bold",
    y=0.99
)

fig.subplots_adjust(
    left=0.02,
    right=0.98,
    bottom=0.05,
    top=0.84,
    wspace=0.08
)

save_figure(
    fig,
    "16_combined_entity_wordclouds"
)


# Figure 17: Individual word clouds
for entity_type in ENTITY_TYPES:
    fig, ax = plt.subplots(
        figsize=(10, 7.5)
    )

    ax.imshow(
        clouds[entity_type],
        interpolation="bilinear"
    )

    ax.set_title(
        f"{entity_type} Entity Word Cloud",
        fontsize=16,
        fontweight="bold",
        pad=15
    )

    ax.axis("off")

    save_figure(
        fig,
        f"17_{entity_type.lower()}_wordcloud"
    )


# Figure 18: Top 20 entities per category
fig, axes = plt.subplots(
    1, 3,
    figsize=(18, 8)
)

for ax, entity_type in zip(axes, ENTITY_TYPES):
    top_entities = frequencies[
        entity_type
    ].most_common(20)

    names = [item[0] for item in top_entities]
    counts = [item[1] for item in top_entities]

    positions = np.arange(len(names))

    ax.barh(
        positions,
        counts,
        color=COLORS[entity_type],
        height=0.7
    )

    ax.set_yticks(positions)
    ax.set_yticklabels(names, fontsize=9)
    ax.invert_yaxis()

    ax.set_title(
        f"{entity_type}: Top 20",
        fontweight="bold",
        pad=12
    )

    ax.set_xlabel("Entity mention frequency")
    ax.grid(
        axis="x",
        color="#E5E9ED",
        linewidth=0.7
    )
    ax.set_axisbelow(True)

    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

fig.suptitle(
    "Top 20 Most Frequent Entities by Category",
    fontsize=16,
    fontweight="bold",
    y=0.98
)

fig.subplots_adjust(
    left=0.13,
    right=0.98,
    bottom=0.10,
    top=0.88,
    wspace=0.85
)

save_figure(
    fig,
    "18_top_20_entities_by_category"
)


# Export exact entity frequencies
rows = []

for entity_type in ENTITY_TYPES:
    for entity, count in frequencies[
        entity_type
    ].most_common():
        rows.append({
            "entity_type": entity_type,
            "entity": entity,
            "frequency": count
        })

frequency_df = pd.DataFrame(rows)

frequency_df.to_csv(
    OUT / "entity_frequencies.csv",
    index=False,
    encoding="utf-8-sig"
)

print(f"\nAll outputs saved to: {OUT}")
print("Entity word cloud visualization: PASS")
