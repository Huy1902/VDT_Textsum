#!/usr/bin/env python3
"""Collect 1,000 balanced Vietnamese documents used by the paper.

Run this file on the computer that contains ``dataset/vietnamese``. The output
``master_data.jsonl`` can then be copied to the computer used for API calls.
This stage performs no network or API operation.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import unicodedata
from pathlib import Path


STYLE_TO_ID = {
    "news": 0,
    "scientific": 1,
    "political": 2,
    "administrative": 3,
}

# source pool, style, number of documents
QUOTAS = (
    ("vims", "news", 125),
    ("vlsp", "news", 125),
    ("functional_scientific", "scientific", 250),
    ("functional_political", "political", 250),
    ("functional_administrative", "administrative", 150),
    ("legal", "administrative", 100),
)


def clean_text(text: str) -> str:
    """Normalize text once while preserving case and evidence offsets."""

    text = unicodedata.normalize("NFC", text or "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\u200b-\u200d\ufeff]", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def duplicate_key(text: str) -> str:
    """Create a lightweight key used only for exact deduplication."""

    return " ".join(clean_text(text).casefold().split())


def make_record(
    text: str,
    style: str,
    source: str,
    reference: str | None = None,
    reference_source: str | None = None,
    group: str | None = None,
) -> dict:
    reference = clean_text(reference) if reference else None
    return {
        "text": clean_text(text),
        "style_id": STYLE_TO_ID[style],
        "style": style,
        "source": source,
        "group": group,
        # ``reference`` is preserved. ``summary`` is the selected SFT target
        # and will later be filled only when no usable reference exists.
        "reference": reference,
        "reference_source": reference_source,
        "summary": reference,
        "target_len": len(reference.split()) if reference else 80,
        "criteria": None,
    }


def load_vims(root: Path) -> list[dict]:
    data_root = root / "ViMs-Dataset-master" / "ViMs" / "ViMs" / "original"
    records = []
    for path in sorted(data_root.glob("Cluster_*/original/*.txt")):
        raw = path.read_text(encoding="utf-8", errors="replace")
        summary_match = re.search(
            r"^Summary:\s*(.*?)\nContent:\s*\n", raw, re.MULTILINE | re.DOTALL
        )
        content_match = re.search(
            r"^Content:\s*\n(.*)$", raw, re.MULTILINE | re.DOTALL
        )
        if not summary_match or not content_match:
            continue
        text = clean_text(content_match.group(1))
        summary = clean_text(summary_match.group(1))
        if len(text) < 100 or not summary:
            continue
        cluster = path.parents[1].name
        records.append(
            make_record(
                text,
                "news",
                "vims",
                summary,
                "human",
                group=f"vims:{cluster}",
            )
        )
    return records


def flatten_text(value) -> str:
    """Flatten the nested article/sentence lists used by VLSP AbMuSu."""

    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return value
    if not isinstance(value, list):
        return ""
    if value and isinstance(value[0], list):
        return "\n\n".join(" ".join(map(str, article)) for article in value)
    return " ".join(map(str, value))


def load_vlsp(root: Path) -> list[dict]:
    records = []
    path = root / "vlsp" / "train.label.jsonl"
    with path.open(encoding="utf-8") as file:
        for line in file:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = clean_text(flatten_text(row.get("text")))
            summary = clean_text(flatten_text(row.get("summary")))
            if len(text) >= 100 and summary:
                records.append(
                    make_record(text, "news", "vlsp", summary, "human")
                )
    return records


FUNCTIONAL_STYLE_MAP = {
    "khoa học": ("functional_scientific", "scientific"),
    "chính luận": ("functional_political", "political"),
    "hành chính - công vụ": ("functional_administrative", "administrative"),
}


def load_functional_styles(root: Path) -> dict[str, list[dict]]:
    pools = {name: [] for name, _ in FUNCTIONAL_STYLE_MAP.values()}
    path = root / "functional_styles.jsonl"
    with path.open(encoding="utf-8") as file:
        for line in file:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            mapping = FUNCTIONAL_STYLE_MAP.get(str(row.get("style", "")).strip())
            if not mapping:
                continue
            source, style = mapping
            text = clean_text(str(row.get("text", "")))
            if len(text) >= 100:
                pools[source].append(make_record(text, style, source))
    return pools


def load_legal(root: Path) -> list[dict]:
    records = []
    path = root / "legal_100_summarization.jsonl"
    with path.open(encoding="utf-8") as file:
        for line in file:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = clean_text(str(row.get("content", "")))
            summary = clean_text(str(row.get("summary", "")))
            if len(text) >= 100 and summary:
                records.append(
                    make_record(
                        text,
                        "administrative",
                        "legal",
                        summary,
                        "gpt-oss-120b",
                    )
                )
    return records


def sample_pool(
    rows: list[dict],
    number: int,
    rng: random.Random,
    used_texts: set[str],
    *,
    unique_groups: bool = False,
) -> list[dict]:
    """Sample without replacement, exact duplicates, or repeated ViMs clusters."""

    rows = list(rows)
    rng.shuffle(rows)
    selected = []
    used_groups = set()
    for row in rows:
        key = duplicate_key(row["text"])
        group = row.get("group")
        if key in used_texts or (unique_groups and group in used_groups):
            continue
        selected.append(row)
        used_texts.add(key)
        if group:
            used_groups.add(group)
        if len(selected) == number:
            return selected
    raise RuntimeError(
        f"Need {number} records but only found {len(selected)} usable records"
    )


def collect(raw_root: Path, seed: int) -> list[dict]:
    functional = load_functional_styles(raw_root)
    pools = {
        "vims": load_vims(raw_root),
        "vlsp": load_vlsp(raw_root),
        "legal": load_legal(raw_root),
        **functional,
    }

    rng = random.Random(seed)
    used_texts: set[str] = set()
    output = []
    for source, style, number in QUOTAS:
        rows = [row for row in pools[source] if row["style"] == style]
        output.extend(
            sample_pool(
                rows,
                number,
                rng,
                used_texts,
                unique_groups=source == "vims",
            )
        )
    return output


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=repo_root / "dataset" / "vietnamese",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=repo_root / "data" / "vietnamese" / "master_data.jsonl",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = collect(args.raw_root, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as file:
        for row in records:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")

    counts = {style: 0 for style in STYLE_TO_ID}
    for row in records:
        counts[row["style"]] += 1
    print(f"Wrote {len(records)} records to {args.output}")
    print("Style counts:", counts)


if __name__ == "__main__":
    main()
