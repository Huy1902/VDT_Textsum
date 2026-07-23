#!/usr/bin/env python3
"""Split the completed Vietnamese master dataset into train/val/test (80/10/10)."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


STYLE_TO_ID = {
    "news": 0,
    "scientific": 1,
    "political": 2,
    "administrative": 3,
}
CRITERION_IDS = [f"{prefix}{number}" for prefix in "IPT" for number in range(1, 5)]
SPLIT_RATIOS = {"train": 0.8, "val": 0.1, "test": 0.1}


def read_jsonl(path: Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON at {path}:{line_number}: {error}") from error
    return records


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def text_key(text: str) -> str:
    return " ".join(text.casefold().split())


def validate_master(records: list[dict]) -> None:
    required = {"text", "style_id", "style", "summary", "criteria"}
    seen_texts = set()
    for index, record in enumerate(records):
        missing = required - record.keys()
        if missing:
            raise ValueError(f"Row {index} is missing fields: {sorted(missing)}")

        style = record["style"]
        if style not in STYLE_TO_ID or record["style_id"] != STYLE_TO_ID[style]:
            raise ValueError(f"Row {index} has an invalid style/style_id pair")
        if not isinstance(record["text"], str) or not record["text"].strip():
            raise ValueError(f"Row {index} has empty text")
        if not isinstance(record["summary"], str) or not record["summary"].strip():
            raise ValueError(f"Row {index} has no accepted summary")

        criteria = record["criteria"]
        if not isinstance(criteria, list) or len(criteria) != 12:
            raise ValueError(f"Row {index} must contain exactly 12 criteria")
        if [row.get("criterion_id") for row in criteria] != CRITERION_IDS:
            raise ValueError(f"Row {index} has missing or out-of-order criteria")

        key = text_key(record["text"])
        if key in seen_texts:
            raise ValueError(f"Row {index} duplicates an earlier source text")
        seen_texts.add(key)


def split_targets(size: int) -> dict[str, int]:
    """Return integer 80/10/10 targets that always sum to ``size``."""

    val_size = round(size * SPLIT_RATIOS["val"])
    test_size = round(size * SPLIT_RATIOS["test"])
    return {"train": size - val_size - test_size, "val": val_size, "test": test_size}


def split_style_groups(
    records: list[dict], rng: random.Random
) -> dict[str, list[dict]]:
    """Assign whole duplicate/topic groups while approaching 80/10/10."""

    groups: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        group = record.get("group")
        key = f"group:{group}" if group else f"record:{text_key(record['text'])}"
        groups[key].append(record)

    shuffled = list(groups.values())
    rng.shuffle(shuffled)
    # Large groups are placed first; the shuffled order resolves equal-size ties.
    shuffled.sort(key=len, reverse=True)

    targets = split_targets(len(records))
    output = {name: [] for name in SPLIT_RATIOS}
    for group in shuffled:
        size = len(group)
        fitting = [
            name for name in SPLIT_RATIOS
            if len(output[name]) + size <= targets[name]
        ]
        if fitting:
            destination = max(
                fitting,
                key=lambda name: (
                    (targets[name] - len(output[name])) / max(targets[name], 1),
                    SPLIT_RATIOS[name],
                ),
            )
        else:
            destination = min(
                SPLIT_RATIOS,
                key=lambda name: len(output[name]) + size - targets[name],
            )
        output[destination].extend(group)
    return output


def split_records(records: list[dict], seed: int = 42) -> dict[str, list[dict]]:
    """Create deterministic, style-stratified splits without group leakage."""

    validate_master(records)
    rng = random.Random(seed)
    by_style: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        by_style[record["style"]].append(record)

    missing_styles = set(STYLE_TO_ID) - by_style.keys()
    if missing_styles:
        raise ValueError(f"Master data is missing styles: {sorted(missing_styles)}")

    splits = {name: [] for name in SPLIT_RATIOS}
    for style in STYLE_TO_ID:
        style_splits = split_style_groups(by_style[style], rng)
        for name in splits:
            splits[name].extend(style_splits[name])
    for records_in_split in splits.values():
        rng.shuffle(records_in_split)
    return splits


def verify_splits(splits: dict[str, list[dict]]) -> None:
    seen_texts: dict[str, str] = {}
    seen_groups: dict[str, str] = {}
    for split_name, records in splits.items():
        for record in records:
            key = text_key(record["text"])
            if key in seen_texts:
                raise AssertionError(f"Text occurs in {seen_texts[key]} and {split_name}")
            seen_texts[key] = split_name

            group = record.get("group")
            if group is not None:
                group = str(group)
                if group in seen_groups and seen_groups[group] != split_name:
                    raise AssertionError(
                        f"Group {group!r} crosses {seen_groups[group]} and {split_name}"
                    )
                seen_groups[group] = split_name


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=repo_root / "data" / "vietnamese" / "master_dataset.jsonl",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=repo_root / "data" / "vietnamese",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = read_jsonl(args.input)
    splits = split_records(records, args.seed)
    verify_splits(splits)

    for name, split in splits.items():
        path = args.output_dir / f"{name}.jsonl"
        write_jsonl(path, split)
        styles = Counter(record["style"] for record in split)
        print(f"{name:>5}: {len(split):4d} -> {path}")
        print(f"       styles={dict(styles)}")


if __name__ == "__main__":
    main()
