import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from tqdm import tqdm


"""
module load miniconda3/24.1.2-py310
conda activate ICPO

python scripts/rl/prepare_unfiltered_dataset.py \
    --dataset-root /fs/scratch/PAS3526/ICPO_5539/chesticpo_v2_1024 \
    --output-dir /fs/scratch/PAS3526/ICPO_5539/RL_dataset \
    --train-size 2000 \
    --val-size 200 \
    --seed 42
"""


DEFAULT_INSTRUCTION = (
    "Return only the letter of the correct option."
)

CONCISE_INSTRUCTION = (
    "Reason in at most 3 short sentences and 256 tokens.\n"
    "Identify the relevant evidence and select one option.\n"
    "Do not double-check or repeat your analysis.\n"
    "Immediately end your reasoning and output only "
    "the corresponding uppercase option letter."
)


# ============================================================
# Load raw Chest-ICPO dataset
# ============================================================

def load_samples(path, expected_split):
    samples = []
    seen_ids = set()
    skipped = Counter()

    with open(path) as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue

            r = json.loads(line)

            # Verify the original split, rather than relabeling it.
            if r["split"] != expected_split:
                raise ValueError(
                    f"{path}, row {idx}: expected split "
                    f"{expected_split}, got {r['split']}"
                )

            # Image-only condition.
            if "img" not in r["conditions"]:
                skipped["no_img_condition"] += 1
                continue

            if not r["images"]:
                raise ValueError(
                    f"Missing images: {r['question_id']}"
                )

            qid = r["question_id"]

            if qid in seen_ids:
                raise ValueError(f"Duplicate question ID: {qid}")

            seen_ids.add(qid)

            # Validate answer letter and answer text.
            options = r["options"]
            answer = r["answer_letter"]

            valid_letters = [
                chr(ord("A") + i)
                for i in range(len(options))
            ]

            if answer not in valid_letters:
                raise ValueError(
                    f"Invalid answer letter: {qid}, {answer}"
                )

            if options[ord(answer) - ord("A")] != r["answer"]:
                raise ValueError(
                    f"Answer text mismatch: {qid}"
                )

            samples.append(r)

    print(f"\nLoaded: {path}")
    print(f"Eligible samples: {len(samples)}")
    print(f"Skipped: {dict(skipped)}")

    return samples


# ============================================================
# Leakage prevention
# ============================================================

def get_patient_ids(sample):
    """
    Extract MIMIC-CXR patient IDs from image paths.

    Example:
        images/files/p17/p17730753/s53230583/xxx.jpg

    Patient ID:
        p17730753

    Includes patients appearing in donation interventions.
    """
    patients = set()

    for image_path in sample["images"]:
        matches = re.findall(
            r"(?:^|/)(p\d{8})(?:/|$)",
            image_path,
        )

        if len(matches) != 1:
            raise ValueError(
                f"Cannot identify patient from {image_path}"
            )

        patients.add(matches[0])

    return patients


def collect_identifiers(samples):
    return {
        "question_ids": {
            r["question_id"] for r in samples
        },
        "bundle_ids": {
            r["bundle_id"] for r in samples
        },
        "patient_ids": {
            patient
            for r in samples
            for patient in get_patient_ids(r)
        },
    }


def remove_validation_overlap(train, val):
    """
    Prevent overlap with the entire eligible validation pool,
    not just the sampled validation subset.
    """
    val_ids = collect_identifiers(val)

    clean_train = []
    removed = Counter()

    for r in train:
        reasons = []

        if r["question_id"] in val_ids["question_ids"]:
            reasons.append("question_overlap")

        if r["bundle_id"] in val_ids["bundle_ids"]:
            reasons.append("bundle_overlap")

        if get_patient_ids(r) & val_ids["patient_ids"]:
            reasons.append("patient_overlap")

        if reasons:
            removed.update(reasons)
            removed["total_removed"] += 1
            continue

        clean_train.append(r)

    print("\nLeakage prevention:")
    print(f"Original train pool: {len(train)}")
    print(f"Clean train pool:    {len(clean_train)}")
    print(f"Removed: {dict(removed)}")

    return clean_train


def verify_no_leakage(train, val):
    train_ids = collect_identifiers(train)
    val_ids = collect_identifiers(val)

    print("\n" + "=" * 60)
    print("FINAL LEAKAGE VERIFICATION")
    print("=" * 60)

    for key in train_ids:
        overlap = train_ids[key] & val_ids[key]

        print(f"{key} overlap: {len(overlap)}")

        if overlap:
            raise ValueError(
                f"Data leakage detected: {key}"
            )

    print("All leakage checks passed.")


# ============================================================
# Balanced sampling
# ============================================================

def balanced_sample(samples, target_size, seed):
    """
    Approximately balance the marginal distributions of:

        1. Answer letters
        2. Intervention variants

    Sample without replacement.

    Joint buckets:
        (answer_letter, variant)

    Greedily prioritize underrepresented answer letters
    and intervention variants.
    """
    if target_size <= 0:
        raise ValueError("Target size must be positive")

    if target_size > len(samples):
        raise ValueError(
            f"Requested {target_size} samples, "
            f"but only {len(samples)} are available"
        )

    rng = random.Random(seed)

    buckets = defaultdict(list)

    for r in samples:
        key = (
            r["answer_letter"],
            r["variant"],
        )
        buckets[key].append(r)

    for bucket in buckets.values():
        rng.shuffle(bucket)

    letters = sorted({
        r["answer_letter"] for r in samples
    })

    variants = sorted({
        r["variant"] for r in samples
    })

    target_per_letter = target_size / len(letters)
    target_per_variant = target_size / len(variants)

    letter_counts = Counter()
    variant_counts = Counter()

    selected = []

    while len(selected) < target_size:

        available = [
            key
            for key, bucket in buckets.items()
            if bucket
        ]

        if not available:
            raise RuntimeError("Sampling pool exhausted")

        # Randomize ties reproducibly.
        rng.shuffle(available)

        def priority(key):
            letter, variant = key

            letter_deficit = (
                target_per_letter - letter_counts[letter]
            ) / target_per_letter

            variant_deficit = (
                target_per_variant - variant_counts[variant]
            ) / target_per_variant

            return letter_deficit + variant_deficit

        best_key = max(available, key=priority)

        sample = buckets[best_key].pop()
        selected.append(sample)

        letter_counts[best_key[0]] += 1
        variant_counts[best_key[1]] += 1

    rng.shuffle(selected)

    return selected


# ============================================================
# Prompt construction
# ============================================================

def temporal_instruction(num_images):
    return (
        f"The following {num_images} chest X-ray images "
        f"are presented in temporal slots T1 to T{num_images}.\n"
        "The images are listed in temporal slot order, "
        f"from T1 to T{num_images}.\n"
        "Image 1 corresponds to T1, "
        "Image 2 to T2, and so on.\n"
    )


def build_prompt(
    r,
    concise_reasoning=False,
    include_indication=True,
):
    num_images = len(r["images"])

    parts = [
        temporal_instruction(num_images)
    ]

    # Handle missing indications, including JSON NaN.
    indication = r.get("indication")

    if (
        include_indication
        and isinstance(indication, str)
        and indication.strip()
    ):
        parts.append(
            f"Clinical indication: {indication.strip()}"
        )

    parts.append("")

    # Preserve the exact supplied image ordering.
    for i in range(num_images):
        parts.append(
            f"Image {i + 1}: <image>"
        )

    parts.append("")
    parts.append("Question:")
    parts.append(r["question"])

    parts.append("")
    parts.append("Options:")

    for i, option in enumerate(r["options"]):
        letter = chr(ord("A") + i)
        parts.append(f"{letter}. {option}")

    parts.append("")

    instruction = (
        CONCISE_INSTRUCTION
        if concise_reasoning
        else DEFAULT_INSTRUCTION
    )

    parts.append(instruction)

    content = "\n".join(parts)

    return [
        {
            "role": "user",
            "content": content,
        }
    ]


# ============================================================
# Convert to veRL format
# ============================================================

def convert_sample(
    r,
    idx,
    dataset_root,
    check_images=True,
    concise_reasoning=False,
    include_indication=True,
):
    messages = build_prompt(
        r,
        concise_reasoning=concise_reasoning,
        include_indication=include_indication,
    )

    image_paths = [
        str((dataset_root / p).resolve())
        for p in r["images"]
    ]

    num_placeholders = messages[0]["content"].count(
        "<image>"
    )

    if num_placeholders != len(image_paths):
        raise ValueError(
            f"{r['question_id']}: "
            f"{num_placeholders} placeholders but "
            f"{len(image_paths)} images"
        )

    if check_images:
        for p in image_paths:
            if not Path(p).is_file():
                raise FileNotFoundError(p)

    return {
        "data_source": "chest_icpo",

        "prompt": messages,

        "images": [
            {"image": p}
            for p in image_paths
        ],

        "ability": "medical_vqa",

        "reward_model": {
            "style": "rule",
            "ground_truth": r["answer_letter"],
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
            "condition": "img",
            "answer": r["answer_letter"],
            "patient_ids": sorted(get_patient_ids(r)),
        },
    }


# ============================================================
# Dataset statistics
# ============================================================

def print_stats(samples, name):
    print("\n" + "=" * 60)
    print(f"{name.upper()} DATASET STATISTICS")
    print("=" * 60)

    print(f"Total samples: {len(samples)}")

    identifiers = collect_identifiers(samples)

    print(
        f"Unique bundles: "
        f"{len(identifiers['bundle_ids'])}"
    )

    print(
        f"Unique patients: "
        f"{len(identifiers['patient_ids'])}"
    )

    fields = [
        "answer_letter",
        "variant",
        "family",
        "relation",
        "finding",
    ]

    for field in fields:
        counts = Counter(r[field] for r in samples)

        print(f"\n{field} distribution:")

        for key, count in sorted(counts.items()):
            pct = 100 * count / len(samples)

            print(
                f"  {key:<30} "
                f"{count:>5} ({pct:>6.2f}%)"
            )

    image_counts = Counter(
        len(r["images"]) for r in samples
    )

    print("\nNumber of images per question:")

    for key, count in sorted(image_counts.items()):
        print(f"  {key} images: {count}")

    # Joint distribution.
    table = pd.crosstab(
        pd.Series(
            [r["variant"] for r in samples],
            name="Variant",
        ),
        pd.Series(
            [r["answer_letter"] for r in samples],
            name="Answer",
        ),
        margins=True,
    )

    print("\nVariant x Answer distribution:")
    print(table.to_string())


# ============================================================
# Save parquet
# ============================================================

def save_dataset(
    samples,
    output_path,
    dataset_root,
    check_images,
    concise_reasoning,
    include_indication,
):
    records = []

    for idx, r in enumerate(
        tqdm(samples, desc=f"Converting {output_path.name}")
    ):
        record = convert_sample(
            r,
            idx,
            dataset_root,
            check_images=check_images,
            concise_reasoning=concise_reasoning,
            include_indication=include_indication,
        )

        records.append(record)

    df = pd.DataFrame(records)

    df.to_parquet(
        output_path,
        index=False,
        engine="pyarrow",
    )

    print(f"\nSaved: {output_path}")
    print(f"Samples: {len(df)}")

    # Verify saved data.
    saved = pd.read_parquet(output_path)

    assert len(saved) == len(samples)

    first = saved.iloc[0]

    print("\nFirst converted prompt:")
    print(first["prompt"][0]["content"])

    print("\nGround truth:")
    print(first["reward_model"])

    print("\nImage paths:")
    for image in first["images"]:
        print(image["image"])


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
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--train-size",
        type=int,
        default=2000,
    )

    parser.add_argument(
        "--val-size",
        type=int,
        default=200,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--skip-image-check",
        action="store_true",
    )

    parser.add_argument(
        "--concise-reasoning",
        action="store_true",
    )

    parser.add_argument(
        "--no-indication",
        action="store_true",
        help="Exclude clinical indication from the prompt",
    )

    args = parser.parse_args()

    dataset_root = args.dataset_root.resolve()

    # --------------------------------------------------------
    # Load ORIGINAL splits.
    # --------------------------------------------------------

    train_pool = load_samples(
        dataset_root / "train.jsonl",
        expected_split="train",
    )

    val_pool = load_samples(
        dataset_root / "val.jsonl",
        expected_split="val",
    )

    # --------------------------------------------------------
    # Prevent leakage BEFORE sampling.
    # --------------------------------------------------------

    train_pool = remove_validation_overlap(
        train_pool,
        val_pool,
    )

    # --------------------------------------------------------
    # Balanced sampling.
    # --------------------------------------------------------

    train_samples = balanced_sample(
        train_pool,
        target_size=args.train_size,
        seed=args.seed,
    )

    val_samples = balanced_sample(
        val_pool,
        target_size=args.val_size,
        seed=args.seed + 1,
    )

    # --------------------------------------------------------
    # Final verification.
    # --------------------------------------------------------

    verify_no_leakage(
        train_samples,
        val_samples,
    )

    print_stats(train_samples, "train")
    print_stats(val_samples, "validation")

    # --------------------------------------------------------
    # Convert and save.
    # --------------------------------------------------------

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    train_output = (
        args.output_dir
        / f"train_balanced_{args.train_size}_seed{args.seed}.parquet"
    )

    val_output = (
        args.output_dir
        / f"val_balanced_{args.val_size}_seed{args.seed}.parquet"
    )

    for samples, output in [
        (train_samples, train_output),
        (val_samples, val_output),
    ]:
        save_dataset(
            samples,
            output,
            dataset_root,
            check_images=not args.skip_image_check,
            concise_reasoning=args.concise_reasoning,
            include_indication=not args.no_indication,
        )

    print("\n" + "=" * 60)
    print("DATASET PREPARATION COMPLETE")
    print("=" * 60)
    print(f"Train: {train_output}")
    print(f"Val:   {val_output}")


if __name__ == "__main__":
    main()