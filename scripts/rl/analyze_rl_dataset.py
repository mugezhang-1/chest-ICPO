import argparse
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
from transformers import AutoTokenizer, AutoProcessor

# Reuse existing analysis functions and plotting styles.
import analyze_dataset as shared

import matplotlib.pyplot as plt


"""
module load miniconda3/24.1.2-py310
conda activate ICPO

python scripts/rl/analyze_rl_dataset.py \
    --train /fs/scratch/PAS3526/ICPO_5539/RL_dataset/train_balanced_2000_seed42.parquet \
    --val /fs/scratch/PAS3526/ICPO_5539/RL_dataset/val_balanced_200_seed42.parquet \
    --output-dir scripts/rl/rl_dataset_analysis \
    --tokenizer Qwen/Qwen3.5-9B \
    --batch-size 4 \
    --group-size 4 \
    --epochs 1 \
    --skip-visual-tokens
"""


"""
module load miniconda3/24.1.2-py310
conda activate ICPO

python scripts/rl/analyze_rl_dataset.py \
    --train /fs/scratch/PAS3526/ICPO_5539/RL_dataset/train_balanced_2000_seed42.parquet \
    --val /fs/scratch/PAS3526/ICPO_5539/RL_dataset/val_balanced_200_seed42.parquet \
    --output-dir scripts/rl/rl_dataset_analysis \
    --tokenizer Qwen/Qwen3.5-9B \
    --batch-size 4 \
    --group-size 4 \
    --epochs 1
"""


# ============================================================
# 1. Load parquet dataset
# ============================================================

def load_dataset(path):
    df = pd.read_parquet(path)

    if df.empty:
        raise ValueError(f"Empty dataset: {path}")

    records = df.to_dict("records")

    print(f"\nLoaded: {path}")
    print(f"Samples: {len(records)}")

    return records


def get_prompt(record):
    return "\n".join(
        msg["content"]
        for msg in record["prompt"]
        if msg["role"] in ("system", "user")
    )


def get_image_paths(record):
    return [
        image["image"]
        for image in record["images"]
    ]


def parse_question(prompt):
    match = re.search(
        r"Question:\s*(.*?)\n\s*Options:",
        prompt,
        flags=re.DOTALL,
    )

    return match.group(1).strip() if match else None


def parse_options(prompt):
    match = re.search(
        r"Options:\s*(.*?)(?:\n\s*\n|$)",
        prompt,
        flags=re.DOTALL,
    )

    if not match:
        return {}

    return {
        letter: text.strip()
        for letter, text in re.findall(
            r"^([A-Z])\.\s*(.+)$",
            match.group(1),
            flags=re.MULTILINE,
        )
    }


# ============================================================
# 2. Visual token counting
# ============================================================

class VisualTokenCounter:
    """
    Count visual tokens using the Qwen image processor.

    Cache image-level token counts because images are reused
    across questions and intervention variants.
    """

    def __init__(self, processor):
        self.image_processor = processor.image_processor
        self.merge_size = self.image_processor.merge_size
        self.cache = {}

    def count_image(self, path):
        if path in self.cache:
            return self.cache[path]

        with Image.open(path) as image:
            image = image.convert("RGB")

            inputs = self.image_processor(
                images=[image],
                return_tensors="np",
            )

        grid = np.asarray(
            inputs["image_grid_thw"]
        )[0]

        num_tokens = int(
            np.prod(grid) // self.merge_size ** 2
        )

        self.cache[path] = num_tokens

        return num_tokens

    def count_images(self, paths):
        # Deliberately count duplicated images separately.
        return sum(
            self.count_image(path)
            for path in paths
        )


# ============================================================
# 3. Build analysis dataframe
# ============================================================

def build_dataframe(
    records,
    tokenizer,
    visual_counter=None,
):
    rows = []

    for record in tqdm(
        records,
        desc="Analyzing samples",
    ):
        info = record["extra_info"]

        prompt = get_prompt(record)
        images = get_image_paths(record)

        question = parse_question(prompt)
        options = parse_options(prompt)

        answer_letter = record[
            "reward_model"
        ]["ground_truth"]

        answer = options.get(answer_letter)

        # Exclude image placeholders from text token count.
        text_prompt = prompt.replace("<image>", "")

        prompt_tokens = len(
            tokenizer.encode(
                text_prompt,
                add_special_tokens=False,
            )
        )

        visual_tokens = (
            visual_counter.count_images(images)
            if visual_counter is not None
            else np.nan
        )

        estimated_input_tokens = (
            prompt_tokens + visual_tokens
            if pd.notna(visual_tokens)
            else np.nan
        )

        rows.append({
            # Dataset identifiers
            "bundle_id": info["bundle_id"],
            "question_id": info["question_id"],
            "split": info["split"],

            # Clinical and reasoning categories
            "family": info["family"],
            "finding": info["finding"],
            "variant": info["variant"],
            "relation": info["relation"],
            "condition": info["condition"],

            # Question and answer
            "question": question,
            "answer": answer,
            "answer_letter": answer_letter,
            "num_options": len(options),

            # Visual information
            "num_images": len(images),
            "visual_tokens": visual_tokens,

            # Prompt lengths
            "prompt_chars": len(text_prompt),
            "prompt_words": len(text_prompt.split()),
            "prompt_tokens": prompt_tokens,
            "estimated_input_tokens": estimated_input_tokens,

            # Data quality checks
            "num_placeholders": prompt.count("<image>"),

            "placeholder_match": (
                prompt.count("<image>") == len(images)
            ),

            "valid_answer": (
                answer_letter in options
            ),

            "prompt_mentions_ground_truth": bool(
                re.search(
                    r"\bground[\s-]+truth\b",
                    prompt,
                    flags=re.IGNORECASE,
                )
            ),

            "prompt_contains_answer_tag": bool(
                re.search(
                    r"<answer>\s*[A-Z]\s*</answer>",
                    prompt,
                    flags=re.IGNORECASE,
                )
            ),

            "answer_metadata_match": (
                info.get("answer") == answer_letter
            ),

            "num_unique_images": len(set(images)),

            "has_duplicate_images": (
                len(images) != len(set(images))
            ),
        })

    return pd.DataFrame(rows)


# ============================================================
# 4. Dataset overview
# ============================================================

def analyze_overview(records, df):
    # Adapt parquet image format to the old analysis format.
    adapted_records = [
        {
            "images": get_image_paths(record)
        }
        for record in records
    ]

    shared.analyze_overview(
        adapted_records,
        df,
    )


# ============================================================
# 5. Computational characteristics
# ============================================================

def analyze_lengths(df, output_dir):
    shared.section("COMPUTATIONAL CHARACTERISTICS")

    columns = [
        "num_images",
        "num_options",
        "prompt_tokens",
        "visual_tokens",
        "estimated_input_tokens",
    ]

    stats = pd.DataFrame({
        column: shared.numerical_stats(df[column])
        for column in columns
    }).T

    print(stats.round(2).to_string())

    stats.to_csv(
        output_dir / "numerical_statistics.csv"
    )

    # Token histograms and family-specific violin plots.
    for column in [
        "prompt_tokens",
        "visual_tokens",
        "estimated_input_tokens",
    ]:
        if df[column].dropna().empty:
            continue

        shared.plot_histogram(
            df[column],
            title=column.replace("_", " ").title(),
            xlabel="Number of tokens",
            path=output_dir / f"{column}_histogram.png",
        )

        shared.plot_family_violin(
            df,
            column=column,
            path=output_dir / f"{column}_by_family.png",
        )

    family_stats = df.groupby("family")[
        columns
    ].agg(["mean", "median", "max"])

    print("\nComputational statistics by family:")
    print(family_stats.round(2).to_string())

    family_stats.to_csv(
        output_dir / "length_statistics_by_family.csv"
    )


# ============================================================
# 6. Input token budget coverage
# ============================================================

def analyze_input_budget(df, output_dir):
    shared.section("INPUT TOKEN BUDGET COVERAGE")

    lengths = df[
        "estimated_input_tokens"
    ].dropna()

    if lengths.empty:
        print("Visual token counting was disabled.")
        return

    budgets = [
        1024,
        2048,
        4096,
        6144,
        8192,
        12288,
        16384,
    ]

    rows = []

    for budget in budgets:
        rows.append({
            "input_budget": budget,

            "within_budget": int(
                (lengths <= budget).sum()
            ),

            "exceeds_budget": int(
                (lengths > budget).sum()
            ),

            "coverage_pct": (
                (lengths <= budget).mean() * 100
            ),
        })

    budget_df = pd.DataFrame(rows)

    print(budget_df.round(2).to_string(index=False))

    budget_df.to_csv(
        output_dir / "input_budget_coverage.csv",
        index=False,
    )

    fig, ax = plt.subplots(figsize=(5.2, 3.6))

    families = shared.get_families(df)

    for i, family in enumerate(families):
        values = np.sort(
            df.loc[
                df["family"] == family,
                "estimated_input_tokens",
            ].dropna().to_numpy()
        )

        if len(values) == 0:
            continue

        cdf = np.arange(
            1, len(values) + 1
        ) / len(values) * 100

        ax.step(
            values,
            cdf,
            where="post",
            color=shared.get_category_color(family, i),
            label=f"{family} ($n={len(values)}$)",
        )

    for budget in [4096, 8192, 16384]:
        ax.axvline(
            budget,
            color="#999999",
            linestyle=":",
            linewidth=0.8,
        )

    ax.set_xlabel("Estimated input tokens")
    ax.set_ylabel("Cumulative coverage (%)")
    ax.set_ylim(0, 103)
    ax.legend(loc="lower right")

    shared.style_axis(ax)

    fig.tight_layout()

    shared.save_figure(
        fig,
        output_dir / "input_tokens_cdf",
    )


# ============================================================
# 7. Joint distribution heatmaps
# ============================================================

def plot_joint_distribution(
    df,
    row,
    col,
    output_dir,
):
    table = pd.crosstab(
        df[row],
        df[col],
    ).sort_index().sort_index(axis=1)

    print(f"\n{row} x {col}:")
    print(table.to_string())

    table.to_csv(
        output_dir / f"{row}_by_{col}.csv"
    )

    fig, ax = plt.subplots(
        figsize=(
            max(4.5, len(table.columns) * 0.75),
            max(3.2, len(table.index) * 0.55),
        )
    )

    values = table.to_numpy()

    im = ax.imshow(
        values,
        cmap="Blues",
        aspect="auto",
        vmin=0,
    )

    threshold = values.max() * 0.55

    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            value = values[i, j]

            ax.text(
                j,
                i,
                f"{value}",
                ha="center",
                va="center",
                color=(
                    "white"
                    if value > threshold
                    else "#222222"
                ),
                fontsize=11,
            )

    ax.set_xticks(
        np.arange(len(table.columns))
    )

    ax.set_xticklabels(table.columns)

    ax.set_yticks(
        np.arange(len(table.index))
    )

    ax.set_yticklabels(table.index)

    ax.set_xlabel(
        col.replace("_", " ").title()
    )

    ax.set_ylabel(
        row.replace("_", " ").title()
    )

    fig.colorbar(
        im,
        ax=ax,
        label="Number of samples",
    )

    fig.tight_layout()

    shared.save_figure(
        fig,
        output_dir / f"{row}_by_{col}_heatmap",
    )


# ============================================================
# 8. Quantify marginal balancing
# ============================================================

def analyze_balance(df, output_dir):
    shared.section("BALANCING ANALYSIS")

    rows = []

    for column in [
        "answer_letter",
        "variant",
        "family",
        "relation",
    ]:
        counts = df[column].value_counts().sort_index()

        observed = counts / counts.sum()

        k = len(counts)
        expected = 1 / k

        # Total variation distance from uniform.
        tv_distance = (
            0.5 * np.abs(observed - expected).sum()
        )

        # Normalized Shannon entropy.
        entropy = -np.sum(
            observed * np.log(observed)
        )

        normalized_entropy = (
            entropy / np.log(k)
            if k > 1
            else 1.0
        )

        rows.append({
            "category": column,
            "num_categories": k,
            "min_count": counts.min(),
            "max_count": counts.max(),
            "max_min_ratio": (
                counts.max() / counts.min()
            ),
            "uniform_target": len(df) / k,
            "tv_distance": tv_distance,
            "normalized_entropy": normalized_entropy,
        })

    balance_df = pd.DataFrame(rows)

    print(balance_df.round(4).to_string(index=False))

    balance_df.to_csv(
        output_dir / "balancing_statistics.csv",
        index=False,
    )


# ============================================================
# 9. Dataset quality checks
# ============================================================

def analyze_quality(df, output_dir):
    shared.section("DATA QUALITY CHECKS")

    columns = [
        "placeholder_match",
        "valid_answer",
        "answer_metadata_match",
        "prompt_mentions_ground_truth",
        "prompt_contains_answer_tag",
        "has_duplicate_images",
        "condition",
    ]

    for column in columns:
        shared.distribution(
            df,
            column,
            output_dir,
        )

    duplicate_ids = df[
        "question_id"
    ].duplicated().sum()

    duplicate_variants = df.duplicated(
        subset=["bundle_id", "variant"]
    ).sum()

    print(f"\nDuplicate question IDs: {duplicate_ids}")
    print(f"Duplicate bundle variants: {duplicate_variants}")

    problematic = df[
        (~df["placeholder_match"])
        | (~df["valid_answer"])
        | (~df["answer_metadata_match"])
        | df["prompt_mentions_ground_truth"]
        | df["prompt_contains_answer_tag"]
    ]

    print(
        f"Potentially problematic samples: "
        f"{len(problematic)}"
    )

    problematic.to_csv(
        output_dir / "problematic_records.csv",
        index=False,
    )

    # Duplicated images are not necessarily errors:
    # they may be intentional duplication interventions.


# ============================================================
# 10. Dataset overview figure
# ============================================================

def plot_dataset_overview(df, output_dir):
    fig, axes = plt.subplots(
        2, 2,
        figsize=(7.0, 5.5),
        layout="constrained",
    )

    panels = [
        ("variant", "(a) Intervention variants"),
        ("relation", "(b) Intervention relations"),
        ("family", "(c) Question families"),
        ("answer_letter", "(d) Answer letters"),
    ]

    for ax, (column, title) in zip(
        axes.flat,
        panels,
    ):
        counts = df[column].value_counts().sort_index()

        labels = counts.index.map(str)

        colors = [
            shared.get_category_color(label, i)
            for i, label in enumerate(labels)
        ]

        bars = ax.bar(
            labels,
            counts.values,
            color=colors,
            width=0.62,
            edgecolor="#333333",
            linewidth=0.4,
        )

        ax.bar_label(
            bars,
            labels=[
                f"{n}\n({n / len(df):.1%})"
                for n in counts.values
            ],
            padding=3,
            fontsize=8.5,
        )

        ax.set_ylim(
            0,
            counts.max() * 1.3,
        )

        ax.set_ylabel("Samples")
        ax.set_title(title, loc="left")

        if column in [
            "variant",
            "answer_letter",
        ]:
            ax.axhline(
                counts.mean(),
                color="#333333",
                linestyle="--",
                linewidth=1.1,
                label="Uniform reference",
            )

            ax.legend(
                loc="upper right",
                fontsize=8,
            )

        if column == "relation":
            plt.setp(
                ax.get_xticklabels(),
                rotation=20,
                ha="right",
            )

        shared.style_axis(ax)

    shared.save_figure(
        fig,
        output_dir / "dataset_overview",
    )


# ============================================================
# 11. Train-validation leakage analysis
# ============================================================

def collect_identifiers(records):
    identifiers = {
        "question_ids": set(),
        "bundle_ids": set(),
        "patient_ids": set(),
        "study_ids": set(),
        "image_paths": set(),
        "exact_prompts": set(),
        "exact_image_sequences": set(),
        "exact_prompt_image_pairs": set(),
    }

    for record in records:
        info = record["extra_info"]
        prompt = get_prompt(record)

        images = tuple(
            str(Path(p).resolve())
            for p in get_image_paths(record)
        )

        for field, key in [
            ("question_id", "question_ids"),
            ("bundle_id", "bundle_ids"),
        ]:
            value = info.get(field)

            if value:
                identifiers[key].add(value)

        identifiers["exact_prompts"].add(prompt)

        identifiers["exact_image_sequences"].add(images)

        identifiers["exact_prompt_image_pairs"].add(
            (prompt, images)
        )

        for path in images:
            identifiers["image_paths"].add(path)

            patient = re.search(
                r"(?:^|/)p(\d{8})(?:/|$)",
                path,
            )

            study = re.search(
                r"(?:^|/)s(\d+)(?:/|$)",
                path,
            )

            if patient:
                identifiers["patient_ids"].add(
                    patient.group(1)
                )

            if patient and study:
                identifiers["study_ids"].add(
                    (
                        patient.group(1),
                        study.group(1),
                    )
                )

    return identifiers


def analyze_leakage(
    train_records,
    val_records,
    output_dir,
):
    shared.section("TRAIN-VALIDATION LEAKAGE ANALYSIS")

    train_ids = collect_identifiers(train_records)
    val_ids = collect_identifiers(val_records)

    rows = []

    for key in train_ids:
        overlap = train_ids[key] & val_ids[key]

        rows.append({
            "identifier": key,

            "train_unique": len(train_ids[key]),

            "val_unique": len(val_ids[key]),

            "overlap": len(overlap),

            "val_overlap_pct": (
                100 * len(overlap) / len(val_ids[key])
                if val_ids[key]
                else 0
            ),
        })

    leakage_df = pd.DataFrame(rows)

    print(leakage_df.round(4).to_string(index=False))

    leakage_df.to_csv(
        output_dir / "train_val_leakage.csv",
        index=False,
    )

    critical_keys = [
        "question_ids",
        "bundle_ids",
        "patient_ids",
        "study_ids",
        "image_paths",
        "exact_image_sequences",
        "exact_prompt_image_pairs",
    ]

    contaminated = [
        key for key in critical_keys
        if train_ids[key] & val_ids[key]
    ]

    if contaminated:
        print(
            "\nWARNING: Cross-split overlap detected:",
            contaminated,
        )
    else:
        print("\nAll critical leakage checks passed.")

    # Identical text prompts may be legitimate if
    # they refer to different patients/images.


# ============================================================
# 12. Train-validation distribution comparison
# ============================================================

def compare_distributions(
    train_df,
    val_df,
    output_dir,
):
    shared.section("TRAIN-VALIDATION COMPARISON")

    columns = [
        "answer_letter",
        "variant",
        "family",
        "relation",
        "finding",
        "num_images",
        "num_options",
    ]

    for column in columns:
        train_pct = (
            train_df[column]
            .value_counts(normalize=True)
            * 100
        )

        val_pct = (
            val_df[column]
            .value_counts(normalize=True)
            * 100
        )

        table = pd.concat(
            [
                train_pct.rename("Train"),
                val_pct.rename("Validation"),
            ],
            axis=1,
        ).fillna(0).sort_index()

        table["difference_pp"] = (
            table["Validation"] - table["Train"]
        )

        print(f"\n{column}:")
        print(table.round(2).to_string())

        table.to_csv(
            output_dir / f"train_val_{column}.csv"
        )

        fig, ax = plt.subplots(
            figsize=(
                max(4.8, len(table) * 0.7),
                3.5,
            )
        )

        x = np.arange(len(table))
        width = 0.36

        ax.bar(
            x - width / 2,
            table["Train"],
            width=width,
            color="#4C72B0",
            label="Training",
            edgecolor="#333333",
            linewidth=0.4,
        )

        ax.bar(
            x + width / 2,
            table["Validation"],
            width=width,
            color="#DD8452",
            label="Validation",
            edgecolor="#333333",
            linewidth=0.4,
        )

        ax.set_xticks(x)
        ax.set_xticklabels(table.index)

        if max(
            len(str(k)) for k in table.index
        ) > 8:
            plt.setp(
                ax.get_xticklabels(),
                rotation=30,
                ha="right",
            )

        ax.set_ylabel("Percentage of samples (%)")

        ax.set_xlabel(
            column.replace("_", " ").title()
        )

        ax.legend()

        shared.style_axis(ax)

        fig.tight_layout()

        shared.save_figure(
            fig,
            output_dir / f"train_val_{column}",
        )


# ============================================================
# 13. Analyze individual split
# ============================================================

def analyze_split(
    records,
    df,
    output_dir,
    args,
    is_train=False,
):
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    analyze_overview(records, df)

    shared.analyze_distributions(
        df,
        output_dir,
    )

    shared.analyze_cross_categories(
        df,
        output_dir,
    )

    shared.analyze_bundles(
        df,
        output_dir,
    )

    analyze_lengths(df, output_dir)
    analyze_input_budget(df, output_dir)
    analyze_quality(df, output_dir)
    analyze_balance(df, output_dir)
    plot_dataset_overview(df, output_dir)

    # Additional joint distributions.
    for row, col in [
        ("variant", "answer_letter"),
        ("family", "variant"),
        ("family", "answer_letter"),
    ]:
        plot_joint_distribution(
            df,
            row,
            col,
            output_dir,
        )

    if is_train:
        shared.analyze_grpo(df, args)

    df.to_csv(
        output_dir / "sample_level_statistics.csv",
        index=False,
    )


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--train", required=True)
    parser.add_argument("--val", required=True)

    parser.add_argument(
        "--output-dir",
        default="./rl_dataset_analysis",
        type=Path,
    )

    parser.add_argument(
        "--tokenizer",
        default="Qwen/Qwen3.5-9B",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--group-size",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--keep-last",
        action="store_true",
    )

    parser.add_argument(
        "--skip-visual-tokens",
        action="store_true",
        help="Skip image preprocessing for faster analysis",
    )

    args = parser.parse_args()

    if min(
        args.batch_size,
        args.group_size,
        args.epochs,
    ) < 1:
        parser.error(
            "Batch size, group size and epochs must be positive."
        )

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    train_records = load_dataset(args.train)
    val_records = load_dataset(args.val)

    # Check leakage before expensive token analysis.
    analyze_leakage(
        train_records,
        val_records,
        args.output_dir,
    )

    print(f"\nLoading tokenizer: {args.tokenizer}")

    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer,
        trust_remote_code=True,
    )

    visual_counter = None

    if not args.skip_visual_tokens:
        print("\nLoading image processor...")

        processor = AutoProcessor.from_pretrained(
            args.tokenizer,
            trust_remote_code=True,
        )

        visual_counter = VisualTokenCounter(
            processor
        )

    train_df = build_dataframe(
        train_records,
        tokenizer,
        visual_counter,
    )

    val_df = build_dataframe(
        val_records,
        tokenizer,
        visual_counter,
    )

    analyze_split(
        train_records,
        train_df,
        args.output_dir / "train",
        args,
        is_train=True,
    )

    analyze_split(
        val_records,
        val_df,
        args.output_dir / "validation",
        args,
    )

    comparison_dir = (
        args.output_dir / "comparison"
    )

    comparison_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    compare_distributions(
        train_df,
        val_df,
        comparison_dir,
    )

    if visual_counter is not None:
        print(
            "\nUnique images processed:",
            len(visual_counter.cache),
        )

    shared.section("ANALYSIS COMPLETE")

    print(
        f"Results saved to: "
        f"{args.output_dir.resolve()}"
    )


if __name__ == "__main__":
    main()
