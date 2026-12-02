
import argparse
import json
import re
from collections import Counter
from pathlib import Path
from transformers import AutoTokenizer

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


"""
Usage:

python scripts/rl/analyze_dataset.py \
    --input /fs/scratch/PAS3526/advikaa/prepared_with_answer_correct_only_img/train.jsonl \
    --output-dir scripts/rl/dataset_analysis \
    --tokenizer Qwen/Qwen3.5-9B \
    --batch-size 4 \
    --group-size 4 \
    --epochs 1
"""



from matplotlib.ticker import (
    MaxNLocator,
    FuncFormatter,
    PercentFormatter,
)
from matplotlib.colors import to_rgba


# ============================================================
# Publication-style plotting configuration
# ============================================================

FAMILY_COLORS = {
    "ICR": "#4C72B0",
    "GTS": "#55A868",
    "TEL": "#C44E52",
}

RELATION_COLORS = {
    "BASE": "#8C96A3",
    "SAME": "#55A868",
    "FLIP": "#C44E52",
    "CHANGE": "#DD8452",
    "ABSTAIN": "#8172B3",
}

PALETTE = [
    "#4C72B0",
    "#55A868",
    "#C44E52",
    "#8172B3",
    "#DD8452",
    "#64B5CD",
    "#937860",
    "#8C96A3",
]

FAMILY_ORDER = ["ICR", "GTS", "TEL"]

LINE_STYLES = {
    "ICR": "-",
    "GTS": "--",
    "TEL": "-.",
}

METRIC_LABELS = {
    "visual_tokens": "Visual tokens",
    "prompt_tokens": "Text tokens",
    "estimated_input_tokens": "Estimated input tokens",
    "response_tokens": "Response tokens",
    "num_images": "Number of images",
    "num_options": "Number of options",
}


plt.rcParams.update({
    # Typography
    "font.family": "serif",
    "font.serif": [
        "Times New Roman",
        "STIXGeneral",
        "DejaVu Serif",
    ],
    "mathtext.fontset": "stix",
    "font.size": 11,

    # Axes
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "axes.titleweight": "normal",
    "axes.linewidth": 0.8,
    "axes.edgecolor": "#333333",
    "axes.labelcolor": "#222222",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,

    # Ticks
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,

    # Grid
    "grid.color": "#D0D0D0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "grid.alpha": 0.55,

    # Legend
    "legend.fontsize": 10,
    "legend.frameon": False,
    "legend.handlelength": 2.0,

    # Lines
    "lines.linewidth": 1.8,

    # Figure
    "figure.dpi": 150,
    "figure.facecolor": "white",
    "axes.facecolor": "white",

    # Export
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
    "savefig.facecolor": "white",

    # Embed TrueType fonts in vector outputs
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",

    # Avoid requiring a system LaTeX installation
    "text.usetex": False,
})


# ============================================================
# Load dataset
# ============================================================

def load_dataset(path):
    records = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    return records


def get_message(record, role):
    return "\n".join(
        msg["content"]
        for msg in record.get("messages", [])
        if msg["role"] == role
    )


def extract_answer(response):
    matches = re.findall(
        r"<answer>\s*([A-Z])\s*</answer>",
        response,
        flags=re.IGNORECASE,
    )

    return matches[-1].upper() if matches else None



def build_dataframe(records, tokenizer):
    rows = []

    for record in records:
        metadata = record["metadata"]
        original = metadata["original"]
        trace = metadata["trace"]

        prompt = get_message(record, "user")
        response = get_message(record, "assistant")



        prompt_tokens = len(
            tokenizer.encode(prompt, add_special_tokens=False)
        )

        response_tokens = len(
            tokenizer.encode(response, add_special_tokens=False)
        )

        visual_tokens = trace.get("visual_tokens")

        estimated_input_tokens = (
            prompt_tokens + visual_tokens
            if visual_tokens is not None
            else None
        )




        images = record.get("images", [])
        extracted_answer = extract_answer(response)
        gt_answer = original.get("answer_letter")

        rows.append({
            # Dataset identifiers
            "bundle_id": original.get("bundle_id"),
            "question_id": original.get("question_id"),
            "split": original.get("split"),

            # Clinical and reasoning categories
            "family": original.get("family"),
            "finding": original.get("finding"),
            "variant": original.get("variant"),
            "relation": original.get("relation"),

            # Question and answer
            "question": original.get("question"),
            "answer": original.get("answer"),
            "answer_letter": gt_answer,
            "num_options": len(original.get("options", [])),

            # Visual information
            "num_images": len(images),
            "visual_tokens": trace.get("visual_tokens"),

            # Prompt / response length
            "prompt_chars": len(prompt),
            "response_chars": len(response),
            "prompt_words": len(prompt.split()),
            "response_words": len(response.split()),


            # Prompt / response token lengths
            "prompt_tokens": prompt_tokens,
            "response_tokens": response_tokens,
            "estimated_input_tokens": estimated_input_tokens,


            # Trace metadata
            "condition": trace.get("condition"),
            "answer_mode": trace.get("answer_mode"),
            "correct": trace.get("correct"),
            "flag": trace.get("flag"),
            "format_ok": trace.get("format_ok"),
            "finish_reason": trace.get("finish_reason"),
            "has_prior_report": trace.get("has_prior_report"),

            # Independent answer verification
            "extracted_answer": extracted_answer,
            "answer_tag_present": extracted_answer is not None,
            "answer_match": (
                gt_answer is not None
                and extracted_answer == gt_answer
            ),

            # Potential leakage indicators
            "trace_mentions_ground_truth": bool(
                re.search(
                    r"\bground[\s-]+truth\b",
                    response,
                    flags=re.IGNORECASE,
                )
            ),
            "prompt_mentions_ground_truth": bool(
                re.search(
                    r"\bground[\s-]+truth\b",
                    prompt,
                    flags=re.IGNORECASE,
                )
            ),
        })

    return pd.DataFrame(rows)


# ============================================================
# Utility functions
# ============================================================

def section(title):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


def distribution(df, column, output_dir):
    counts = df[column].value_counts(dropna=False)

    table = pd.DataFrame({
        "count": counts,
        "percentage": counts / len(df) * 100,
    })

    print(f"\n{column}:")
    print(table.round(2).to_string())

    table.to_csv(output_dir / f"{column}_distribution.csv")

    return counts


def numerical_stats(series):
    series = pd.to_numeric(series, errors="coerce").dropna()

    if series.empty:
        return {}

    return {
        "count": len(series),
        "min": series.min(),
        "mean": series.mean(),
        "std": series.std(),
        "median": series.median(),
        "p90": series.quantile(0.90),
        "p95": series.quantile(0.95),
        "max": series.max(),
    }


def save_figure(fig, path):
    """
    Export publication-quality figures in both
    raster and vector formats.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(path.with_suffix(".png"), dpi=600)
    fig.savefig(path.with_suffix(".pdf"))

    plt.close(fig)


def style_axis(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.grid(
        True,
        axis=grid_axis,
        linestyle="--",
        linewidth=0.6,
        alpha=0.5,
    )

    ax.set_axisbelow(True)

    ax.tick_params(
        axis="both",
        which="major",
        direction="out",
        length=3.5,
        width=0.8,
    )


def format_tokens(x, pos=None):
    """Format large token counts compactly."""
    if abs(x) >= 1000:
        return f"{x / 1000:g}k"

    return f"{x:g}"


def get_category_color(category, index=0):
    category = str(category)

    if category in FAMILY_COLORS:
        return FAMILY_COLORS[category]

    if category in RELATION_COLORS:
        return RELATION_COLORS[category]

    return PALETTE[index % len(PALETTE)]


def get_families(df):
    available = df["family"].dropna().unique()

    ordered = [
        family
        for family in FAMILY_ORDER
        if family in available
    ]

    ordered += sorted(
        set(available) - set(ordered)
    )

    return ordered



def plot_distribution(counts, title, path):
    counts = counts.copy()
    counts.index = counts.index.map(str)

    if counts.empty:
        return

    labels = counts.index.tolist()
    values = counts.values
    total = values.sum()

    colors = [
        get_category_color(label, i)
        for i, label in enumerate(labels)
    ]

    horizontal = (
        max(len(label) for label in labels) > 12
        or len(labels) > 8
    )

    if horizontal:
        fig, ax = plt.subplots(
            figsize=(5.6, max(2.6, len(labels) * 0.36))
        )

        bars = ax.barh(
            labels,
            values,
            color=colors,
            height=0.66,
            edgecolor="#333333",
            linewidth=0.4,
            alpha=0.9,
        )

        annotations = [
            f"{v:,} ({v / total:.1%})"
            for v in values
        ]

        ax.bar_label(
            bars,
            labels=annotations,
            padding=5,
            fontsize=10,
        )

        ax.invert_yaxis()
        ax.set_xlabel(
            "Number of bundles"
            if "bundle_size" in str(path)
            else "Number of samples"
        )
        ax.set_xlim(0, values.max() * 1.36)

        ax.xaxis.set_major_locator(
            MaxNLocator(nbins=5, integer=True)
        )

        style_axis(ax, grid_axis="x")

    else:
        fig, ax = plt.subplots(figsize=(4.8, 3.3))

        bars = ax.bar(
            labels,
            values,
            width=0.60,
            color=colors,
            edgecolor="#333333",
            linewidth=0.4,
            alpha=0.9,
        )

        annotations = [
            f"{v:,}\n({v / total:.1%})"
            for v in values
        ]

        ax.bar_label(
            bars,
            labels=annotations,
            padding=4,
            fontsize=9.5,
            linespacing=1.1,
        )

        ax.set_ylabel(
            "Number of bundles"
            if "bundle_size" in str(path)
            else "Number of samples"
        )
        ax.set_ylim(0, values.max() * 1.25)

        ax.yaxis.set_major_locator(
            MaxNLocator(nbins=5, integer=True)
        )

        if max(len(label) for label in labels) > 7:
            plt.setp(
                ax.get_xticklabels(),
                rotation=25,
                ha="right",
            )

        style_axis(ax)

    # The paper caption can provide the figure title.
    ax.set_title(title, pad=10)

    fig.tight_layout()
    save_figure(fig, path)




def plot_histogram(series, title, xlabel, path):
    series = pd.to_numeric(
        series, errors="coerce"
    ).dropna()

    if series.empty:
        return

    values = series.to_numpy()

    fig, ax = plt.subplots(figsize=(4.8, 3.3))

    # Freedman-Diaconis bin width, with limits
    # to avoid excessively dense histograms.
    bins = np.histogram_bin_edges(values, bins="fd")
    num_bins = int(np.clip(len(bins) - 1, 10, 50))

    ax.hist(
        values,
        bins=num_bins,
        color=PALETTE[0],
        alpha=0.82,
        edgecolor="white",
        linewidth=0.6,
    )

    mean = series.mean()
    median = series.median()
    p90 = series.quantile(0.90)

    ax.axvline(
        mean,
        color="#C44E52",
        linestyle="--",
        linewidth=1.6,
        label=f"Mean: {mean:,.0f}",
    )

    ax.axvline(
        median,
        color="#333333",
        linestyle=":",
        linewidth=1.6,
        label=f"Median: {median:,.0f}",
    )

    ax.axvline(
        p90,
        color="#8172B3",
        linestyle="-.",
        linewidth=1.3,
        label=f"P90: {p90:,.0f}",
    )

    metric = Path(path).stem.replace("_histogram", "")

    ax.set_xlabel(
        METRIC_LABELS.get(metric, xlabel)
    )
    ax.set_ylabel("Number of samples")
    ax.set_title(title, pad=10)

    ax.xaxis.set_major_formatter(
        FuncFormatter(format_tokens)
    )

    ax.yaxis.set_major_locator(
        MaxNLocator(nbins=5, integer=True)
    )

    ax.legend(loc="upper right")

    style_axis(ax)

    fig.tight_layout()
    save_figure(fig, path)


def plot_family_violin(df, column, path):
    families = get_families(df)

    data = []

    for family in families:
        values = pd.to_numeric(
            df.loc[df["family"] == family, column],
            errors="coerce",
        ).dropna().to_numpy()

        if len(values):
            data.append((family, values))

    if not data:
        return

    families = [family for family, _ in data]
    values = [v for _, v in data]
    positions = np.arange(1, len(families) + 1)

    fig, ax = plt.subplots(figsize=(4.6, 3.7))

    # --------------------------------------------------------
    # Violin: distribution density
    # --------------------------------------------------------

    for i, (family, v) in enumerate(data):
        color = get_category_color(family, i)
        position = positions[i]

        # KDE requires nonconstant observations.
        if len(v) > 1 and np.ptp(v) > 0:
            violin = ax.violinplot(
                [v],
                positions=[position],
                widths=0.78,
                showmeans=False,
                showmedians=False,
                showextrema=False,
                bw_method="scott",
                points=200,
            )

            for body in violin["bodies"]:
                body.set_facecolor(
                    to_rgba(color, 0.20)
                )
                body.set_edgecolor(color)
                body.set_linewidth(1.1)
                body.set_alpha(None)

    # --------------------------------------------------------
    # Boxplot: median, quartiles, whiskers
    # --------------------------------------------------------

    box = ax.boxplot(
        values,
        positions=positions,
        widths=0.23,
        patch_artist=True,
        showfliers=True,
        showmeans=False,
        whis=1.5,
        medianprops={
            "color": "white",
            "linewidth": 1.8,
        },
        whiskerprops={
            "linewidth": 1.1,
        },
        capprops={
            "linewidth": 1.1,
        },
        flierprops={
            "marker": "o",
            "markersize": 2.5,
            "markerfacecolor": "none",
            "markeredgecolor": "#777777",
            "markeredgewidth": 0.5,
            "alpha": 0.5,
        },
    )

    for i, patch in enumerate(box["boxes"]):
        color = get_category_color(families[i], i)

        patch.set_facecolor(color)
        patch.set_edgecolor(color)
        patch.set_linewidth(1.0)

        for whisker in box["whiskers"][2*i:2*i+2]:
            whisker.set_color(color)

        for cap in box["caps"][2*i:2*i+2]:
            cap.set_color(color)

    # --------------------------------------------------------
    # Mean marker
    # --------------------------------------------------------

    for i, v in enumerate(values):
        ax.scatter(
            positions[i],
            np.mean(v),
            marker="D",
            s=23,
            color="white",
            edgecolor="#333333",
            linewidth=0.8,
            zorder=5,
        )

    ax.set_xticks(positions)
    ax.set_xticklabels([
        f"{family}\n($n={len(v)}$)"
        for family, v in data
    ])

    ax.set_xlabel("Question family")

    ax.set_ylabel(
        METRIC_LABELS.get(
            column,
            column.replace("_", " ").title(),
        )
    )

    ax.yaxis.set_major_formatter(
        FuncFormatter(format_tokens)
    )

    style_axis(ax)

    fig.tight_layout()
    save_figure(fig, path)



def plot_response_cdf(df, path):
    fig, ax = plt.subplots(figsize=(5.2, 3.6))

    families = get_families(df)
    budgets = [512, 1024, 2048, 4096, 8192, 16384]

    all_lengths = pd.to_numeric(
        df["response_tokens"],
        errors="coerce",
    ).dropna().to_numpy()

    all_lengths = all_lengths[all_lengths > 0]

    if len(all_lengths) == 0:
        plt.close(fig)
        return

    xmin = min(512, all_lengths.min()) * 0.9
    xmax = max(16384, all_lengths.max()) * 1.05

    for i, family in enumerate(families):
        lengths = pd.to_numeric(
            df.loc[
                df["family"] == family,
                "response_tokens",
            ],
            errors="coerce",
        ).dropna().to_numpy()

        lengths = np.sort(lengths[lengths > 0])

        if len(lengths) == 0:
            continue

        color = get_category_color(family, i)

        # Extend the empirical CDF to both axis limits.
        x = np.concatenate([
            [xmin],
            lengths,
            [xmax],
        ])

        y = np.concatenate([
            [0],
            np.arange(1, len(lengths) + 1)
            / len(lengths) * 100,
            [100],
        ])

        ax.step(
            x,
            y,
            where="post",
            color=color,
            linestyle=LINE_STYLES.get(family, "-"),
            linewidth=2.0,
            label=f"{family} ($n={len(lengths)}$)",
        )

        # Exact empirical coverage at each budget.
        coverage = (
            np.searchsorted(
                lengths,
                budgets,
                side="right",
            )
            / len(lengths) * 100
        )

        ax.scatter(
            budgets,
            coverage,
            s=19,
            color=color,
            edgecolor="white",
            linewidth=0.5,
            zorder=4,
        )

    for budget in budgets:
        ax.axvline(
            budget,
            color="#999999",
            linestyle=":",
            linewidth=0.8,
            alpha=0.7,
            zorder=0,
        )

    ax.set_xscale("log", base=2)
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(0, 103)

    ax.set_xticks(budgets)
    ax.set_xticklabels([
        "512", "1k", "2k", "4k", "8k", "16k"
    ])

    ax.set_yticks([0, 25, 50, 75, 100])
    ax.yaxis.set_major_formatter(
        PercentFormatter(xmax=100, decimals=0)
    )

    ax.set_xlabel("Response token budget")
    ax.set_ylabel("Cumulative coverage")

    ax.legend(
        loc="lower right",
        handlelength=2.5,
    )

    style_axis(ax)

    fig.tight_layout()
    save_figure(fig, path)





def plot_dataset_overview(df, output_dir):
    fig, axes = plt.subplots(
        2, 2,
        figsize=(7.0, 5.5),
        layout="constrained",
    )


    # ========================================================
    # (a) Intervention variant distribution
    # ========================================================

    ax = axes[0, 0]

    # Keep this because panel (c) still uses it.
    families = get_families(df)

    counts = df["variant"].value_counts().sort_index()

    bars = ax.bar(
        counts.index,
        counts.values,
        color=[
            PALETTE[i % len(PALETTE)]
            for i in range(len(counts))
        ],
        width=0.60,
        edgecolor="#333333",
        linewidth=0.4,
    )

    total = counts.sum()

    ax.bar_label(
        bars,
        labels=[
            f"{v}\n({v / total:.1%})"
            for v in counts.values
        ],
        padding=3,
        fontsize=8.5,
        linespacing=1.1,
    )

    ax.set_ylim(0, counts.max() * 1.28)
    ax.set_ylabel("Samples")
    ax.set_title("(a) Intervention variants", loc="left")

    ax.yaxis.set_major_locator(
        MaxNLocator(nbins=5, integer=True)
    )

    ax.axhline(
        counts.mean(),
        color="#333333",
        linestyle="--",
        linewidth=1.2,
        alpha=0.8,
        label="Uniform reference",
        zorder=3,
    )

    ax.legend(
        loc="upper right",
        fontsize=8,
        handlelength=1.8,
    )

    style_axis(ax)

    

    # ========================================================
    # (b) Intervention distribution
    # ========================================================

    ax = axes[0, 1]

    counts = df["relation"].value_counts()

    relations = [
        r for r in RELATION_COLORS
        if r in counts.index
    ]

    relations += [
        r for r in counts.index
        if r not in relations
    ]

    counts = counts.reindex(relations)

    bars = ax.bar(
        counts.index,
        counts.values,
        color=[
            get_category_color(r, i)
            for i, r in enumerate(relations)
        ],
        width=0.62,
        edgecolor="#333333",
        linewidth=0.4,
    )

    ax.bar_label(
        bars,
        padding=3,
        fontsize=9,
    )

    ax.set_ylim(0, counts.max() * 1.18)
    ax.set_ylabel("Samples")
    ax.set_title("(b) Intervention relations", loc="left")

    plt.setp(
        ax.get_xticklabels(),
        fontsize=8,
        rotation=20,
        ha="right",
    )

    style_axis(ax)

    # ========================================================
    # (c) Response token distributions
    # ========================================================

    ax = axes[1, 0]

    valid_data = []

    for family in families:
        v = df.loc[
            df["family"] == family,
            "response_tokens",
        ].dropna().to_numpy()

        if len(v):
            valid_data.append((family, v))

    positions = np.arange(1, len(valid_data) + 1)

    for i, (family, v) in enumerate(valid_data):
        color = get_category_color(family, i)

        if len(v) > 1 and np.ptp(v) > 0:
            violin = ax.violinplot(
                [v],
                positions=[positions[i]],
                widths=0.75,
                showextrema=False,
            )

            for body in violin["bodies"]:
                body.set_facecolor(color)
                body.set_edgecolor(color)
                body.set_alpha(0.23)

        ax.boxplot(
            [v],
            positions=[positions[i]],
            widths=0.22,
            patch_artist=True,
            manage_ticks=False,
            showfliers=True,
            boxprops=dict(
                facecolor=color,
                edgecolor=color,
            ),
            medianprops=dict(
                color="white",
                linewidth=1.5,
            ),
            whiskerprops=dict(color=color),
            capprops=dict(color=color),
            flierprops=dict(
                markersize=2,
                markeredgewidth=0.5,
                alpha=0.4,
            ),
        )

        ax.scatter(
            positions[i],
            np.mean(v),
            marker="D",
            s=13,
            color="white",
            edgecolor="#333333",
            linewidth=0.6,
            zorder=5,
        )

    ax.set_xticks(positions)
    ax.set_xticklabels([
        family for family, _ in valid_data
    ])

    ax.set_ylabel("Response tokens")
    ax.set_title("(c) Reasoning lengths", loc="left")

    ax.yaxis.set_major_formatter(
        FuncFormatter(format_tokens)
    )

    style_axis(ax)

    # ========================================================
    # (d) Answer letter distribution
    # ========================================================

    ax = axes[1, 1]

    counts = df["answer_letter"].value_counts().sort_index()

    bars = ax.bar(
        counts.index,
        counts.values,
        color=[
            PALETTE[i % len(PALETTE)]
            for i in range(len(counts))
        ],
        width=0.60,
        edgecolor="#333333",
        linewidth=0.4,
    )

    total = counts.sum()

    ax.bar_label(
        bars,
        labels=[
            f"{v}\n({v / total:.1%})"
            for v in counts.values
        ],
        padding=3,
        fontsize=8.5,
        linespacing=1.1,
    )

    ax.set_ylim(0, counts.max() * 1.28)
    ax.set_ylabel("Samples")
    ax.set_title("(d) Answer letter distribution", loc="left")

    ax.yaxis.set_major_locator(
        MaxNLocator(nbins=5, integer=True)
    )


    ax.axhline(
        counts.mean(),
        color="#333333",
        linestyle="--",
        linewidth=1.2,
        alpha=0.8,
        label="Uniform reference",
        zorder=3,
    )

    ax.legend(
        loc="upper right",
        fontsize=8,
        handlelength=1.8,
    )

    style_axis(ax)


    save_figure(
        fig,
        output_dir / "dataset_overview.png",
    )


# ============================================================
# 1. Dataset overview
# ============================================================

def analyze_overview(records, df):
    section("1. DATASET OVERVIEW")

    all_images = [
        image
        for record in records
        for image in record.get("images", [])
    ]

    unique_images = set(all_images)

    patients = set()
    studies = set()

    for image in unique_images:
        patient = re.search(r"(?:^|/)p(\d{8})(?:/|$)", image)
        study = re.search(r"(?:^|/)s(\d+)(?:/|$)", image)

        if patient:
            patients.add(patient.group(1))

        if patient and study:
            studies.add((patient.group(1), study.group(1)))

    print(f"Total samples:             {len(df)}")
    print(f"Unique question IDs:       {df['question_id'].nunique()}")
    print(f"Unique question texts:     {df['question'].nunique()}")
    print(f"Unique bundles:            {df['bundle_id'].nunique()}")
    print(f"Unique patients:           {len(patients)}")
    print(f"Unique studies:            {len(studies)}")
    print(f"Unique images:             {len(unique_images)}")
    print(f"Total image occurrences:   {len(all_images)}")
    print(f"Question families:         {df['family'].nunique()}")
    print(f"Clinical findings:         {df['finding'].nunique()}")
    print(f"Intervention relations:    {df['relation'].nunique()}")
    print(f"Variants:                  {df['variant'].nunique()}")

    reuse = Counter(all_images)

    if reuse:
        print(f"Mean image reuse:          {np.mean(list(reuse.values())):.2f}")
        print(f"Maximum image reuse:       {max(reuse.values())}")


# ============================================================
# 2. Categorical distributions
# ============================================================

def analyze_distributions(df, output_dir):
    section("2. CATEGORICAL DISTRIBUTIONS")

    columns = [
        "family",
        "finding",
        "relation",
        "variant",
        "answer_letter",
        "answer",
        "num_options",
        "num_images",
    ]

    for column in columns:
        counts = distribution(df, column, output_dir)

        if column in ["num_images", "num_options", "answer_letter"]:
            counts = counts.sort_index()

        plot_distribution(
            counts,
            title=column.replace("_", " ").title(),
            path=output_dir / f"{column}_distribution.png",
        )

    intervention_ratio = (df["relation"] != "BASE").mean()

    print(
        f"\nIntervention samples: "
        f"{intervention_ratio * 100:.2f}%"
    )


# ============================================================
# 3. Cross-category analysis
# ============================================================

def analyze_cross_categories(df, output_dir):
    section("3. CROSS-CATEGORY ANALYSIS")

    pairs = [
        ("family", "relation"),
        ("family", "finding"),
        ("family", "answer_letter"),
        ("family", "num_images"),
        ("family", "num_options"),
        ("variant", "relation"),
        ("finding", "relation"),
    ]

    for row, col in pairs:
        table = pd.crosstab(df[row], df[col])

        normalized = pd.crosstab(
            df[row],
            df[col],
            normalize="index",
        ) * 100

        print(f"\n{row} x {col}:")
        print(table.to_string())

        table.to_csv(
            output_dir / f"{row}_by_{col}.csv"
        )

        normalized.to_csv(
            output_dir / f"{row}_by_{col}_percentage.csv"
        )


# ============================================================
# 4. Bundle and intervention analysis
# ============================================================

def analyze_bundles(df, output_dir):
    section("4. BUNDLE ANALYSIS")

    bundles = df.groupby("bundle_id")
    bundle_sizes = bundles.size()

    print(f"Total bundles:          {len(bundle_sizes)}")
    print(f"Mean bundle size:       {bundle_sizes.mean():.2f}")
    print(f"Median bundle size:     {bundle_sizes.median():.2f}")
    print(f"Minimum bundle size:    {bundle_sizes.min()}")
    print(f"Maximum bundle size:    {bundle_sizes.max()}")

    bundle_distribution = bundle_sizes.value_counts().sort_index()

    print("\nBundle size distribution:")
    print(bundle_distribution.to_string())

    plot_distribution(
        bundle_distribution,
        title="Samples per Question Bundle",
        path=output_dir / "bundle_size_distribution.png",
    )

    base_counts = (
        df[df["relation"] == "BASE"]
        .groupby("bundle_id")
        .size()
        .reindex(bundle_sizes.index, fill_value=0)
    )

    missing_base = base_counts[base_counts == 0]
    multiple_base = base_counts[base_counts > 1]

    print(f"\nBundles without BASE:   {len(missing_base)}")
    print(f"Bundles with >1 BASE:   {len(multiple_base)}")

    relation_counts = pd.crosstab(
        df["bundle_id"],
        df["relation"],
    )

    bundle_summary = pd.DataFrame({
        "num_samples": bundle_sizes,
        "num_base": base_counts,
        "num_variants": bundles["variant"].nunique(),
    }).join(relation_counts.add_prefix("relation_"))

    bundle_summary.to_csv(
        output_dir / "bundle_summary.csv"
    )

    # Number of base/intervention pairs available
    pair_counts = Counter()

    for _, group in bundles:
        if (group["relation"] == "BASE").any():
            for relation in group["relation"]:
                if relation != "BASE":
                    pair_counts[relation] += 1

    print("\nAvailable BASE-intervention pairs:")

    for relation, count in pair_counts.items():
        print(f"  {relation:<12} {count}")

    print(f"  {'TOTAL':<12} {sum(pair_counts.values())}")


# ============================================================
# 5. Computational characteristics
# ============================================================

def analyze_lengths(df, output_dir):
    section("5. COMPUTATIONAL CHARACTERISTICS")

    columns = [
        "num_images",
        "num_options",
        "visual_tokens",
        "prompt_tokens",
        "estimated_input_tokens",
        "response_tokens",
    ]

    # --------------------------------------------------------
    # Overall numerical statistics
    # --------------------------------------------------------

    stats = pd.DataFrame({
        column: numerical_stats(df[column])
        for column in columns
    }).T

    print(stats.round(2).to_string())

    stats.to_csv(
        output_dir / "numerical_statistics.csv"
    )

    # --------------------------------------------------------
    # Token length histograms
    # --------------------------------------------------------

    token_columns = [
        "visual_tokens",
        "prompt_tokens",
        "estimated_input_tokens",
        "response_tokens",
    ]

    for column in token_columns:
        plot_histogram(
            df[column],
            title=column.replace("_", " ").title(),
            xlabel="Number of tokens",
            path=output_dir / f"{column}_histogram.png",
        )

    # --------------------------------------------------------
    # Computational statistics by family
    # --------------------------------------------------------

    family_stats = df.groupby("family")[
        [
            "num_images",
            "visual_tokens",
            "prompt_tokens",
            "estimated_input_tokens",
            "response_tokens",
        ]
    ].agg(["mean", "median", "max"])

    print("\nComputational statistics by family:")
    print(family_stats.round(2).to_string())

    family_stats.to_csv(
        output_dir / "length_statistics_by_family.csv"
    )

    # --------------------------------------------------------
    # Token length boxplots by family
    # --------------------------------------------------------

    families = sorted(df["family"].dropna().unique())

    for column in token_columns:
        values = [
            df.loc[
                df["family"] == family, column
            ].dropna().values
            for family in families
        ]

        if not families:
            continue

        fig, ax = plt.subplots(figsize=(7, 4.5))

        ax.boxplot(
            values,
            tick_labels=families,
            showfliers=True,
            patch_artist=True,
            boxprops=dict(facecolor="lightsteelblue"),
            medianprops=dict(color="black"),
        )

        ax.set_xlabel("Question family")
        ax.set_ylabel("Number of tokens")
        ax.set_title(
            column.replace("_", " ").title()
            + " by Question Family"
        )

        ax.grid(axis="y", alpha=0.2)

        fig.tight_layout()
        fig.savefig(
            output_dir / f"{column}_by_family.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close(fig)

    # --------------------------------------------------------
    # Response budget coverage
    # --------------------------------------------------------

    section("5.1 RESPONSE TOKEN BUDGET COVERAGE")

    budgets = [
        256,
        512,
        1024,
        2048,
        3072,
        4096,
        6144,
        8192,
        16384,
    ]

    rows = []

    for budget in budgets:
        within_budget = (
            df["response_tokens"] <= budget
        ).sum()

        exceeds_budget = (
            df["response_tokens"] > budget
        ).sum()

        rows.append({
            "token_budget": budget,
            "within_budget": within_budget,
            "exceeds_budget": exceeds_budget,
            "coverage_pct": within_budget / len(df) * 100,
            "exceeds_pct": exceeds_budget / len(df) * 100,
        })

    budget_df = pd.DataFrame(rows)

    print(budget_df.round(2).to_string(index=False))

    budget_df.to_csv(
        output_dir / "response_budget_coverage.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Response budget coverage by family
    # --------------------------------------------------------

    family_budget_rows = []

    for family, group in df.groupby("family"):
        for budget in budgets:
            family_budget_rows.append({
                "family": family,
                "token_budget": budget,
                "coverage_pct": (
                    group["response_tokens"] <= budget
                ).mean() * 100,
                "exceeds_pct": (
                    group["response_tokens"] > budget
                ).mean() * 100,
            })

    family_budget_df = pd.DataFrame(family_budget_rows)

    coverage_table = family_budget_df.pivot(
        index="token_budget",
        columns="family",
        values="coverage_pct",
    )

    print("\nResponse budget coverage by family (%):")
    print(coverage_table.round(2).to_string())

    coverage_table.to_csv(
        output_dir / "response_budget_coverage_by_family.csv"
    )

    # --------------------------------------------------------
    # Empirical CDF of response token lengths
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(8, 5))

    for family, group in df.groupby("family"):
        lengths = np.sort(
            group["response_tokens"].dropna().values
        )

        if len(lengths) == 0:
            continue

        cdf = np.arange(1, len(lengths) + 1) / len(lengths)

        ax.step(
            lengths,
            cdf * 100,
            where="post",
            label=family,
            linewidth=2,
        )

    for budget in [1024, 2048, 4096, 8192]:
        ax.axvline(
            budget,
            color="gray",
            linestyle="--",
            linewidth=0.8,
            alpha=0.6,
        )

    ax.set_xlabel("Response tokens")
    ax.set_ylabel("Cumulative coverage (%)")
    ax.set_title("Response Token Length Distribution")
    ax.set_ylim(0, 105)
    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(
        output_dir / "response_tokens_cdf.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)




# ============================================================
# 6. Data quality checks
# ============================================================

def analyze_quality(df, output_dir):
    section("6. DATA QUALITY CHECKS")

    boolean_columns = [
        "correct",
        "format_ok",
        "has_prior_report",
        "answer_tag_present",
        "answer_match",
        "trace_mentions_ground_truth",
        "prompt_mentions_ground_truth",
    ]

    for column in boolean_columns:
        distribution(df, column, output_dir)

    for column in [
        "condition",
        "answer_mode",
        "flag",
        "finish_reason",
    ]:
        distribution(df, column, output_dir)

    duplicate_ids = df["question_id"].duplicated().sum()

    duplicate_variants = df.duplicated(
        subset=["bundle_id", "variant"]
    ).sum()

    print(f"\nDuplicate question IDs:     {duplicate_ids}")
    print(f"Duplicate bundle variants: {duplicate_variants}")

    inconsistent = df[
        (df["flag"] == "inconsistent")
        | (~df["answer_match"])
    ]

    print(f"Potentially problematic records: {len(inconsistent)}")

    inconsistent.to_csv(
        output_dir / "problematic_records.csv",
        index=False,
    )

    # Check whether each answer letter is valid
    invalid_answer_rows = []

    for idx, row in df.iterrows():
        answer = row["answer_letter"]

        if (
            not isinstance(answer, str)
            or len(answer) != 1
            or not (
                0 <= ord(answer.upper()) - ord("A")
                < row["num_options"]
            )
        ):
            invalid_answer_rows.append(idx)

    print(f"Invalid answer letters:     {len(invalid_answer_rows)}")

    df.loc[invalid_answer_rows].to_csv(
        output_dir / "invalid_answers.csv",
        index=False,
    )


# ============================================================
# 7. GRPO training statistics
# ============================================================

def analyze_grpo(df, args):
    section("7. GRPO TRAINING STATISTICS")

    n = len(df)
    batch_size = args.batch_size
    group_size = args.group_size
    epochs = args.epochs

    full_steps = n // batch_size
    remainder = n % batch_size

    if args.keep_last:
        steps_per_epoch = full_steps + int(remainder > 0)
        prompts_per_epoch = n
    else:
        steps_per_epoch = full_steps
        prompts_per_epoch = full_steps * batch_size

    rollouts_per_step = batch_size * group_size
    rollouts_per_epoch = prompts_per_epoch * group_size

    print(f"Dataset size:                 {n}")
    print(f"Global prompt batch size:     {batch_size}")
    print(f"GRPO group size:              {group_size}")
    print(f"Rollouts per full step:       {rollouts_per_step}")
    print(f"Epochs:                       {epochs}")
    print(f"Drop last:                    {not args.keep_last}")
    print(f"Steps per epoch:              {steps_per_epoch}")
    print(f"Prompts used per epoch:       {prompts_per_epoch}")
    print(f"Prompts dropped per epoch:    {n - prompts_per_epoch}")
    print(f"Rollouts per epoch:           {rollouts_per_epoch}")
    print(f"Total rollout steps:          {steps_per_epoch * epochs}")
    print(f"Total rollouts:               {rollouts_per_epoch * epochs}")

    if args.keep_last and remainder:
        print(f"Rollouts in final step:       {remainder * group_size}")

    # Estimate visual token workload across rollouts
    mean_visual_tokens = df["visual_tokens"].mean()

    if pd.notna(mean_visual_tokens):
        visual_tokens_per_step = (
            mean_visual_tokens * rollouts_per_step
        )

        print(
            f"Est. visual token occurrences / full step: "
            f"{visual_tokens_per_step:,.0f}"
        )

        print(
            f"Est. visual token occurrences / epoch: "
            f"{mean_visual_tokens * rollouts_per_epoch:,.0f}"
        )


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", default="./dataset_analysis")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--keep-last", action="store_true")
    parser.add_argument("--tokenizer", type=str, default="Qwen/Qwen3.5-9B")
    args = parser.parse_args()

    if min(args.batch_size, args.group_size, args.epochs) < 1:
        parser.error("Batch size, group size and epochs must be positive.")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    records = load_dataset(args.input)

    if not records:
        raise ValueError("Dataset is empty.")

    print(f"Loading tokenizer: {args.tokenizer}")

    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer,
        trust_remote_code=True,
    )

    print("Tokenizer loaded successfully.")
    df = build_dataframe(records, tokenizer)

    analyze_overview(records, df)
    analyze_distributions(df, output_dir)
    analyze_cross_categories(df, output_dir)
    analyze_bundles(df, output_dir)
    analyze_lengths(df, output_dir)
    plot_dataset_overview(df, output_dir)
    analyze_quality(df, output_dir)
    analyze_grpo(df, args)

    df.to_csv(
        output_dir / "sample_level_statistics.csv",
        index=False,
    )

    section("ANALYSIS COMPLETE")
    print(f"Results saved to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
