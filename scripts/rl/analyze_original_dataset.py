import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from transformers import AutoTokenizer, AutoProcessor

import analyze_dataset as shared
import analyze_rl_dataset as rl

import matplotlib.pyplot as plt


"""
module load miniconda3/24.1.2-py310
conda activate ICPO

python scripts/rl/analyze_original_dataset.py \
    --dataset-root /fs/scratch/PAS3526/ICPO_5539/chesticpo_v2_1024 \
    --output-dir scripts/rl/eval_dataset_analysis \
    --tokenizer Qwen/Qwen3.5-9B \
    --condition img
"""


# ============================================================
# 1. Load original JSONL dataset
# ============================================================

def load_jsonl(path, expected_split):
    records = []
    seen_ids = set()

    with open(path, encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue

            r = json.loads(line)

            if r["split"] != expected_split:
                raise ValueError(
                    f"{path}, row {idx}: "
                    f"expected {expected_split}, "
                    f"got {r['split']}"
                )

            qid = r["question_id"]

            if qid in seen_ids:
                raise ValueError(
                    f"Duplicate question ID: {qid}"
                )

            seen_ids.add(qid)
            records.append(r)

    if not records:
        raise ValueError(f"Empty dataset: {path}")

    print(f"\nLoaded: {path}")
    print(f"Total questions: {len(records)}")

    return records


# ============================================================
# 2. Analyze the full corpus before modality filtering
# ============================================================

def analyze_raw_corpus(records, output_dir):
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    shared.section("FULL RAW CORPUS STATISTICS")

    df = pd.DataFrame(records)

    print(f"Total questions: {len(df)}")
    print(f"Unique bundles: {df['bundle_id'].nunique()}")
    print(f"Unique question IDs: {df['question_id'].nunique()}")

    # --------------------------------------------------------
    # Available modality conditions
    # --------------------------------------------------------

    condition_counts = Counter(
        condition
        for r in records
        for condition in r["conditions"]
    )

    condition_table = pd.DataFrame([
        {
            "condition": condition,
            "num_questions": count,
            "coverage_pct": count / len(records) * 100,
        }
        for condition, count in sorted(
            condition_counts.items()
        )
    ])

    print("\nAvailable modality conditions:")
    print(
        condition_table.round(2).to_string(index=False)
    )

    print(
        f"\nTotal question-condition pairs: "
        f"{sum(condition_counts.values())}"
    )

    condition_table.to_csv(
        output_dir / "condition_coverage.csv",
        index=False,
    )

    # Conditions are not mutually exclusive.
    fig, ax = plt.subplots(figsize=(4.8, 3.3))

    bars = ax.bar(
        condition_table["condition"],
        condition_table["coverage_pct"],
        color=shared.PALETTE[:len(condition_table)],
        width=0.62,
        edgecolor="#333333",
        linewidth=0.4,
    )

    ax.bar_label(
        bars,
        labels=[
            f"{p:.1f}%"
            for p in condition_table["coverage_pct"]
        ],
        padding=4,
    )

    ax.set_ylabel("Question coverage (%)")
    ax.set_ylim(0, 115)

    shared.style_axis(ax)
    fig.tight_layout()

    shared.save_figure(
        fig,
        output_dir / "condition_coverage",
    )

    # --------------------------------------------------------
    # Full-corpus categorical distributions
    # --------------------------------------------------------

    for column in [
        "family",
        "finding",
        "variant",
        "relation",
        "answer_letter",
        "answer",
    ]:
        counts = shared.distribution(
            df,
            column,
            output_dir,
        )

        shared.plot_distribution(
            counts.sort_index(),
            title=column.replace("_", " ").title(),
            path=output_dir / f"{column}_distribution",
        )

    # --------------------------------------------------------
    # Modality availability by intervention variant
    # --------------------------------------------------------

    condition_rows = [
        {
            "variant": r["variant"],
            "condition": condition,
        }
        for r in records
        for condition in r["conditions"]
    ]

    condition_df = pd.DataFrame(condition_rows)

    rl.plot_joint_distribution(
        condition_df,
        "variant",
        "condition",
        output_dir,
    )


# ============================================================
# 3. Construct original benchmark prompts
# ============================================================

def build_prompt(r, condition):
    num_images = len(r["images"])

    show_images = condition in ("img", "img_prior")
    show_impressions = condition in (
        "img_prior",
        "text_only",
    )

    if show_images:
        lead = (
            f"The following {num_images} chest X-ray images "
            "are from the same patient, labeled "
            f"T1 to T{num_images} in chronological order."
        )
    else:
        lead = (
            f"A patient had {num_images} chest X-ray "
            "examinations, labeled "
            f"T1 to T{num_images} in chronological order. "
            "The images are not available; "
            "only the text below is."
        )

    parts = [lead]

    # Handles None and NaN indications.
    indication = r.get("indication")

    if (
        isinstance(indication, str)
        and indication.strip()
    ):
        parts.append(
            f"Clinical indication: {indication.strip()}"
        )

    impressions = r.get(
        "prior_impressions",
        [None] * num_images,
    )

    if len(impressions) != num_images:
        raise ValueError(
            f"Image/impression alignment mismatch: "
            f"{r['question_id']}"
        )

    for i in range(num_images):

        if show_images:
            parts.append(f"T{i + 1}: <image>")

        impression = impressions[i]

        if (
            show_impressions
            and isinstance(impression, str)
            and impression.strip()
        ):
            parts.append(
                f"Report impression for T{i + 1}: "
                f"{impression}"
            )

    parts.extend([
        "",
        "Question:",
        r["question"],
        "",
        "Options:",
    ])

    for i, option in enumerate(r["options"]):
        letter = chr(ord("A") + i)

        parts.append(
            f"{letter}. {option}"
        )

    parts.extend([
        "",
        "Return only the letter of the correct option.",
    ])

    return "\n".join(parts)


# ============================================================
# 4. Adapt raw records to existing RL analysis format
# ============================================================

def adapt_records(
    records,
    dataset_root,
    condition,
):
    adapted = []

    skipped = Counter()

    for idx, r in enumerate(records):

        if condition not in r["conditions"]:
            skipped["condition_unavailable"] += 1
            continue

        # Validate each variant's ground truth.
        answer = r["answer_letter"]

        valid_letters = [
            chr(ord("A") + i)
            for i in range(len(r["options"]))
        ]

        if answer not in valid_letters:
            raise ValueError(
                f"Invalid answer: {r['question_id']}"
            )

        if r["options"][valid_letters.index(answer)] != r["answer"]:
            raise ValueError(
                f"Answer mismatch: {r['question_id']}"
            )

        prompt = build_prompt(r, condition)

        images = (
            [
                {
                    "image": str(
                        (dataset_root / p).resolve()
                    )
                }
                for p in r["images"]
            ]
            if condition != "text_only"
            else []
        )

        if prompt.count("<image>") != len(images):
            raise ValueError(
                f"Placeholder mismatch: "
                f"{r['question_id']}"
            )

        adapted.append({
            "data_source": "chest_icpo",

            "prompt": [
                {
                    "role": "user",
                    "content": prompt,
                }
            ],

            "images": images,

            "ability": "medical_vqa",

            "reward_model": {
                "style": "rule",
                "ground_truth": answer,
            },

            "extra_info": {
                "index": idx,
                "split": r["split"],
                "question_id": r["question_id"],
                "bundle_id": r["bundle_id"],
                "family": r["family"],
                "finding": r["finding"],
                "variant": r["variant"],
                "relation": r["relation"],
                "condition": condition,
                "answer": answer,
            },
        })

    print(f"\nSelected condition: {condition}")
    print(f"Original questions: {len(records)}")
    print(f"Eligible questions: {len(adapted)}")
    print(f"Skipped: {dict(skipped)}")

    if not adapted:
        raise ValueError(
            f"No eligible records for {condition}"
        )

    return adapted


# ============================================================
# 5. Analyze original clinical context availability
# ============================================================

def analyze_clinical_context(records, output_dir):
    shared.section("CLINICAL CONTEXT AVAILABILITY")

    rows = []

    for r in records:
        indication = r.get("indication")

        has_indication = (
            isinstance(indication, str)
            and bool(indication.strip())
        )

        impressions = r.get("prior_impressions", [])

        num_reports = sum(
            isinstance(v, str) and bool(v.strip())
            for v in impressions
        )

        rows.append({
            "question_id": r["question_id"],
            "family": r["family"],
            "variant": r["variant"],
            "has_indication": has_indication,
            "num_prior_reports": num_reports,
            "has_prior_report": num_reports > 0,
            "num_images": len(r["images"]),
        })

    df = pd.DataFrame(rows)

    print(
        f"Clinical indication coverage: "
        f"{df['has_indication'].mean():.2%}"
    )

    print(
        f"Prior report coverage: "
        f"{df['has_prior_report'].mean():.2%}"
    )

    print(
        f"Mean prior reports per question: "
        f"{df['num_prior_reports'].mean():.2f}"
    )

    for column in [
        "has_indication",
        "has_prior_report",
        "num_prior_reports",
    ]:
        counts = shared.distribution(
            df,
            column,
            output_dir,
        )

        shared.plot_distribution(
            counts.sort_index(),
            title=column.replace("_", " ").title(),
            path=output_dir / f"{column}_distribution",
        )

    family_stats = df.groupby("family")[
        [
            "has_indication",
            "has_prior_report",
            "num_prior_reports",
            "num_images",
        ]
    ].mean()

    print("\nClinical context by question family:")
    print(family_stats.round(4).to_string())

    family_stats.to_csv(
        output_dir / "clinical_context_by_family.csv"
    )


# ============================================================
# 6. Audit split overlap using original image paths
# ============================================================

def audit_records(records, dataset_root):
    """
    Retain source images for leakage auditing regardless
    of the selected model input condition.
    """

    result = []

    for r in records:
        result.append({
            "prompt": [
                {
                    "role": "user",
                    "content": build_prompt(r, "img"),
                }
            ],
            "images": [
                {
                    "image": str(
                        (dataset_root / p).resolve()
                    )
                }
                for p in r["images"]
            ],
            "extra_info": {
                "question_id": r["question_id"],
                "bundle_id": r["bundle_id"],
            },
        })

    return result


def analyze_split_overlap(
    records_a,
    records_b,
    dataset_root,
    name_a,
    name_b,
    output_dir,
):
    shared.section(
        f"{name_a.upper()}–{name_b.upper()} OVERLAP"
    )

    ids_a = rl.collect_identifiers(
        audit_records(records_a, dataset_root)
    )

    ids_b = rl.collect_identifiers(
        audit_records(records_b, dataset_root)
    )

    rows = []

    for key in ids_a:
        overlap = ids_a[key] & ids_b[key]

        rows.append({
            "identifier": key,
            f"{name_a}_unique": len(ids_a[key]),
            f"{name_b}_unique": len(ids_b[key]),
            "overlap": len(overlap),
            f"{name_b}_overlap_pct": (
                100 * len(overlap) / len(ids_b[key])
                if ids_b[key]
                else np.nan
            ),
        })

    table = pd.DataFrame(rows)

    print(table.round(4).to_string(index=False))

    table.to_csv(
        output_dir / f"{name_a}_{name_b}_overlap.csv",
        index=False,
    )

    return table


# ============================================================
# 7. Validation-test distribution comparison
# ============================================================

def compare_val_test(val_df, test_df, output_dir):
    shared.section("VALIDATION–TEST COMPARISON")

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    for column in [
        "answer_letter",
        "variant",
        "family",
        "relation",
        "finding",
        "num_images",
        "num_options",
    ]:
        val_pct = (
            val_df[column]
            .value_counts(normalize=True) * 100
        )

        test_pct = (
            test_df[column]
            .value_counts(normalize=True) * 100
        )

        table = pd.concat(
            [
                val_pct.rename("Validation"),
                test_pct.rename("Test"),
            ],
            axis=1,
        ).fillna(0).sort_index()

        table["difference_pp"] = (
            table["Test"] - table["Validation"]
        )

        print(f"\n{column}:")
        print(table.round(2).to_string())

        table.to_csv(
            output_dir / f"val_test_{column}.csv"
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
            table["Validation"],
            width=width,
            color="#4C72B0",
            edgecolor="#333333",
            linewidth=0.4,
            label="Validation",
        )

        ax.bar(
            x + width / 2,
            table["Test"],
            width=width,
            color="#DD8452",
            edgecolor="#333333",
            linewidth=0.4,
            label="Test",
        )

        ax.set_xticks(x)
        ax.set_xticklabels(table.index)

        if max(len(str(k)) for k in table.index) > 8:
            plt.setp(
                ax.get_xticklabels(),
                rotation=30,
                ha="right",
            )

        ax.set_xlabel(
            column.replace("_", " ").title()
        )

        ax.set_ylabel("Percentage of samples (%)")
        ax.legend()

        shared.style_axis(ax)
        fig.tight_layout()

        shared.save_figure(
            fig,
            output_dir / f"val_test_{column}",
        )


# ============================================================
# 8. Analyze individual original split
# ============================================================

def analyze_original_split(
    raw_records,
    dataset_root,
    tokenizer,
    visual_counter,
    output_dir,
    args,
):
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    raw_dir = output_dir / "full_corpus"

    # Analyze all questions, including variants that are
    # unavailable under the selected condition.
    analyze_raw_corpus(
        raw_records,
        raw_dir,
    )

    analyze_clinical_context(
        raw_records,
        raw_dir,
    )

    # Analyze the selected benchmark condition.
    records = adapt_records(
        raw_records,
        dataset_root,
        args.condition,
    )

    df = rl.build_dataframe(
        records,
        tokenizer,
        visual_counter,
    )

    if args.condition == "text_only":
        df["visual_tokens"] = 0
        df["estimated_input_tokens"] = df["prompt_tokens"]

    condition_dir = output_dir / args.condition

    rl.analyze_split(
        records,
        df,
        condition_dir,
        args,
        is_train=False,
    )

    return records, df


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset-root",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--output-dir",
        default="./original_dataset_analysis",
        type=Path,
    )

    parser.add_argument(
        "--tokenizer",
        default="Qwen/Qwen3.5-9B",
    )

    parser.add_argument(
        "--condition",
        choices=[
            "img",
            "img_prior",
            "text_only",
        ],
        default="img",
    )

    parser.add_argument(
        "--count-visual-tokens",
        action="store_true",
        help="Enable expensive image processor analysis",
    )

    parser.add_argument(
        "--audit-train",
        action="store_true",
        help="Also check train-val and train-test overlap",
    )

    args = parser.parse_args()

    root = args.dataset_root.resolve()

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    val_raw = load_jsonl(
        root / "val.jsonl",
        expected_split="val",
    )

    test_raw = load_jsonl(
        root / "test.jsonl",
        expected_split="test",
    )

    # --------------------------------------------------------
    # Check overlap BEFORE computational analysis.
    # --------------------------------------------------------

    analyze_split_overlap(
        val_raw,
        test_raw,
        root,
        "val",
        "test",
        args.output_dir,
    )

    if args.audit_train:
        train_raw = load_jsonl(
            root / "train.jsonl",
            expected_split="train",
        )

        analyze_split_overlap(
            train_raw,
            val_raw,
            root,
            "train",
            "val",
            args.output_dir,
        )

        analyze_split_overlap(
            train_raw,
            test_raw,
            root,
            "train",
            "test",
            args.output_dir,
        )

    # --------------------------------------------------------
    # Load tokenizer.
    # --------------------------------------------------------

    print(f"\nLoading tokenizer: {args.tokenizer}")

    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer,
        trust_remote_code=True,
    )

    visual_counter = None

    if (
        args.count_visual_tokens
        and args.condition != "text_only"
    ):
        processor = AutoProcessor.from_pretrained(
            args.tokenizer,
            trust_remote_code=True,
        )

        visual_counter = rl.VisualTokenCounter(
            processor
        )

    # --------------------------------------------------------
    # Analyze both full splits.
    # --------------------------------------------------------

    val_records, val_df = analyze_original_split(
        val_raw,
        root,
        tokenizer,
        visual_counter,
        args.output_dir / "validation",
        args,
    )

    test_records, test_df = analyze_original_split(
        test_raw,
        root,
        tokenizer,
        visual_counter,
        args.output_dir / "test",
        args,
    )

    # --------------------------------------------------------
    # Compare selected benchmark condition.
    # --------------------------------------------------------

    compare_val_test(
        val_df,
        test_df,
        args.output_dir / "comparison" / args.condition,
    )

    if visual_counter is not None:
        print(
            f"\nUnique images processed: "
            f"{len(visual_counter.cache)}"
        )

    shared.section("ANALYSIS COMPLETE")

    print(f"Condition: {args.condition}")
    print(f"Validation questions: {len(val_df)}")
    print(f"Test questions: {len(test_df)}")
    print(f"Results: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()