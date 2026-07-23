#!/usr/bin/env python3
"""Create canonical 80/10/10 splits and task-specific Vietnamese SFT data."""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path


STYLE_TO_ID = {
    "báo_chí": 0,
    "khoa_học": 1,
    "chính_luận": 2,
    "hành_chính": 3,
}
SPLIT_RATIOS = {"train": 0.8, "val": 0.1, "test": 0.1}
REQUIRED_FIELDS = {
    "source_text",
    "style_id",
    "origin_style",
    "style_key",
    "target_structure",
    "key_sentences",
    "abstractive_summary",
}

EXTRACTOR_SYSTEM = (
    "Bạn là một mô hình AI chuyên trích xuất thông tin tiếng Việt. "
    "Nhiệm vụ của bạn là xác định chuỗi cấu trúc dựa trên văn phong được yêu cầu, "
    "sau đó trích xuất 2-3 câu then chốt nhất từ văn bản gốc."
)
ABSTRACTOR_ANNOTATED_SYSTEM = (
    "Bạn là một mô hình AI chuyên tóm tắt văn bản tiếng Việt. "
    "Bạn phải viết bản tóm tắt trừu tượng tuân thủ nghiêm ngặt chuỗi cấu trúc "
    "được yêu cầu, sử dụng thông tin từ bản kế hoạch <plan> và văn bản gốc."
)
ABSTRACTOR_NATURAL_SYSTEM = (
    "Bạn là một mô hình AI chuyên tóm tắt văn bản tiếng Việt. "
    "Hãy viết một bản tóm tắt tự nhiên, trung thành và cô đọng từ kế hoạch "
    "và văn bản gốc. Không xuất XML, Markdown hoặc nhãn cấu trúc."
)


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


def naturalize_summary(summary: str) -> str:
    """Remove wrappers and line-leading structure labels from a summary."""
    summary_match = re.search(r"<summary>(.*?)</summary>", summary, flags=re.DOTALL)
    if summary_match:
        summary = summary_match.group(1)
    summary = re.sub(r"</?summary>", "", summary, flags=re.IGNORECASE)
    summary = re.sub(r"^\s*\[[^\]]+\]\s*:?\s*", "", summary, flags=re.MULTILINE)
    summary = re.sub(r"</?[^>]+>", "", summary)
    return " ".join(summary.split())


def add_natural_reference(record: dict) -> dict:
    """Prefer an existing reference; otherwise naturalize the teacher annotation."""
    reference = record.get("reference")
    if isinstance(reference, str) and reference.strip():
        natural = naturalize_summary(reference)
        source = record.get("reference_source") or "reference"
    else:
        natural = naturalize_summary(record["abstractive_summary"])
        model = record.get("generation_model") or "teacher"
        source = f"teacher:{model}"
    if not natural:
        raise ValueError("Could not create a natural summary")
    return {
        **record,
        "natural_summary": natural,
        "natural_summary_source": source,
    }


def validate_master(records: list[dict]) -> None:
    seen_texts = set()
    for index, record in enumerate(records):
        missing = REQUIRED_FIELDS - record.keys()
        if missing:
            raise ValueError(f"Row {index} is missing fields: {sorted(missing)}")
        style_key = record["style_key"]
        if (
            style_key not in STYLE_TO_ID
            or record["style_id"] != STYLE_TO_ID[style_key]
        ):
            raise ValueError(f"Row {index} has an invalid style_key/style_id pair")
        for field in (
            "source_text",
            "target_structure",
            "key_sentences",
            "abstractive_summary",
        ):
            if not isinstance(record[field], str) or not record[field].strip():
                raise ValueError(f"Row {index} has empty {field}")
        if "<plan>" not in record["key_sentences"]:
            raise ValueError(f"Row {index} has no <plan> block")
        if "<summary>" not in record["abstractive_summary"]:
            raise ValueError(f"Row {index} has no <summary> block")

        key = text_key(record["source_text"])
        if key in seen_texts:
            raise ValueError(f"Row {index} duplicates an earlier source text")
        seen_texts.add(key)


def split_targets(size: int) -> dict[str, int]:
    val_size = round(size * SPLIT_RATIOS["val"])
    test_size = round(size * SPLIT_RATIOS["test"])
    return {
        "train": size - val_size - test_size,
        "val": val_size,
        "test": test_size,
    }


def split_style_groups(
    records: list[dict],
    rng: random.Random,
) -> dict[str, list[dict]]:
    """Keep topic groups together while approaching per-style 80/10/10 targets."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        group = record.get("group")
        group_key = (
            f"group:{group}"
            if group
            else f"text:{text_key(record['source_text'])}"
        )
        groups[group_key].append(record)

    shuffled = list(groups.values())
    rng.shuffle(shuffled)
    shuffled.sort(key=len, reverse=True)

    targets = split_targets(len(records))
    result = {name: [] for name in SPLIT_RATIOS}
    for group in shuffled:
        fitting = [
            name
            for name in SPLIT_RATIOS
            if len(result[name]) + len(group) <= targets[name]
        ]
        if fitting:
            destination = max(
                fitting,
                key=lambda name: (
                    targets[name] - len(result[name]),
                    SPLIT_RATIOS[name],
                ),
            )
        else:
            destination = min(
                SPLIT_RATIOS,
                key=lambda name: (
                    len(result[name]) + len(group) - targets[name],
                    len(result[name]),
                ),
            )
        result[destination].extend(group)
    return result


def split_records(records: list[dict], seed: int) -> dict[str, list[dict]]:
    validate_master(records)
    by_style: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        by_style[record["style_key"]].append(record)

    missing_styles = set(STYLE_TO_ID) - by_style.keys()
    if missing_styles:
        raise ValueError(f"Master dataset is missing styles: {sorted(missing_styles)}")

    rng = random.Random(seed)
    splits = {name: [] for name in SPLIT_RATIOS}
    for style_key in STYLE_TO_ID:
        style_splits = split_style_groups(by_style[style_key], rng)
        for split_name in splits:
            splits[split_name].extend(style_splits[split_name])
    for split in splits.values():
        rng.shuffle(split)
    return splits


def verify_splits(splits: dict[str, list[dict]], total: int) -> None:
    if sum(map(len, splits.values())) != total:
        raise AssertionError("Split sizes do not sum to the master size")

    seen_texts: dict[str, str] = {}
    seen_groups: dict[str, str] = {}
    for split_name, records in splits.items():
        for record in records:
            key = text_key(record["source_text"])
            if key in seen_texts:
                raise AssertionError(
                    f"A source text occurs in {seen_texts[key]} and {split_name}"
                )
            seen_texts[key] = split_name

            group = record.get("group")
            if group is not None:
                group = str(group)
                previous = seen_groups.get(group)
                if previous is not None and previous != split_name:
                    raise AssertionError(
                        f"Group {group!r} crosses {previous} and {split_name}"
                    )
                seen_groups[group] = split_name


def classifier_record(record: dict) -> dict:
    return {
        "text": record["source_text"],
        "label": record["style_id"],
        "style_key": record["style_key"],
    }


def extractor_record(record: dict) -> dict:
    return {
        "messages": [
            {"role": "system", "content": EXTRACTOR_SYSTEM},
            {
                "role": "user",
                "content": (
                    f"[Văn phong: {record['origin_style']}]\n\n"
                    f"Văn bản gốc:\n{record['source_text']}"
                ),
            },
            {
                "role": "assistant",
                "content": (
                    f"[Cấu trúc: {record['target_structure']}]\n\n"
                    f"{record['key_sentences']}"
                ),
            },
        ],
        "style_key": record["style_key"],
        "domain": record.get("domain"),
    }


def abstractor_user(record: dict) -> str:
    return (
        f"[Văn phong: {record['origin_style']}]\n"
        f"[Cấu trúc: {record['target_structure']}]\n\n"
        f"{record['key_sentences']}\n\n"
        f"Văn bản gốc:\n{record['source_text']}"
    )


def annotated_abstractor_record(record: dict) -> dict:
    return {
        "messages": [
            {"role": "system", "content": ABSTRACTOR_ANNOTATED_SYSTEM},
            {"role": "user", "content": abstractor_user(record)},
            {"role": "assistant", "content": record["abstractive_summary"]},
        ],
        "style_key": record["style_key"],
        "summary_source": f"teacher:{record.get('generation_model') or 'unknown'}",
    }


def natural_abstractor_record(record: dict) -> dict:
    return {
        "messages": [
            {"role": "system", "content": ABSTRACTOR_NATURAL_SYSTEM},
            {"role": "user", "content": abstractor_user(record)},
            {"role": "assistant", "content": record["natural_summary"]},
        ],
        "style_key": record["style_key"],
        "summary_source": record["natural_summary_source"],
    }


def write_task_data(
    output_root: Path,
    splits: dict[str, list[dict]],
) -> None:
    """Write train/val data for every fine-tuning task."""
    formatters = {
        "classifier": classifier_record,
        "extractor": extractor_record,
        "abstractor_annotated": annotated_abstractor_record,
        "abstractor_natural": natural_abstractor_record,
    }
    for task, formatter in formatters.items():
        for split_name in ("train", "val"):
            formatted = [formatter(record) for record in splits[split_name]]
            write_jsonl(output_root / task / f"{split_name}.jsonl", formatted)


def report_split(name: str, records: list[dict]) -> None:
    styles = Counter(record["style_key"] for record in records)
    sources = Counter(record["natural_summary_source"] for record in records)
    print(f"{name:>5}: {len(records):4d}")
    print(f"       styles={dict(sorted(styles.items()))}")
    print(f"       summary_sources={dict(sorted(sources.items()))}")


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
    records = [add_natural_reference(record) for record in read_jsonl(args.input)]
    splits = split_records(records, args.seed)
    verify_splits(splits, len(records))

    split_root = args.output_dir / "splits"
    print(f"Master: {len(records)} records")
    for split_name, records_in_split in splits.items():
        write_jsonl(split_root / f"{split_name}.jsonl", records_in_split)
        report_split(split_name, records_in_split)

    write_task_data(args.output_dir, splits)
    print(f"Canonical splits: {split_root}")
    print("Task datasets: classifier, extractor, abstractor_annotated, abstractor_natural")


if __name__ == "__main__":
    main()
