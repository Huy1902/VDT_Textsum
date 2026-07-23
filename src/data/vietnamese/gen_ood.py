#!/usr/bin/env python3
"""Build two deterministic 100-example OOD summarization test sets."""

from __future__ import annotations

import argparse
import json
import random
import re
import unicodedata
from pathlib import Path


def clean_text(text: str, *, desegment: bool = False) -> str:
    text = unicodedata.normalize("NFC", text or "")
    if desegment:
        text = text.replace("_", " ")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    return text.strip()


def text_key(text: str) -> str:
    return " ".join(text.casefold().split())


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_vietnews(directory: Path) -> list[dict]:
    """Load title/reference/body blocks from VietNews ``test_tokenized``."""

    records = []
    for path in sorted(directory.glob("*.txt.seg")):
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        if len(lines) < 5:
            continue
        title = clean_text(lines[0], desegment=True)
        reference = clean_text(lines[2], desegment=True)
        text = clean_text("\n".join(line for line in lines[4:] if line.strip()), desegment=True)
        if not text or not reference:
            continue
        records.append(
            {
                "text": text,
                "reference": reference,
                "reference_source": "human",
                "target_len": len(reference.split()),
                "source": "vietnews",
                "source_id": path.stem.removesuffix(".txt"),
                "split": "test",
                "title": title,
                # VietNews is treated as journalistic-domain data.
                "style_id": 0,
                "style": "news",
            }
        )
    return records


def load_wikilingua(path: Path) -> list[dict]:
    """Load Vietnamese WikiLingua ``src``/``tgt`` sentence lists."""

    records = []
    for index, row in enumerate(read_jsonl(path)):
        source = row.get("src", row.get("source"))
        target = row.get("tgt", row.get("target"))
        if isinstance(source, list):
            source = " ".join(map(str, source))
        if isinstance(target, list):
            target = " ".join(map(str, target))
        text = clean_text(source if isinstance(source, str) else "")
        reference = clean_text(target if isinstance(target, str) else "")
        if not text or not reference:
            continue
        records.append(
            {
                "text": text,
                "reference": reference,
                "reference_source": "human",
                "target_len": len(reference.split()),
                "source": "wikilingua",
                "source_id": str(index),
                "split": "test",
                "title": None,
                # WikiLingua is not assigned a gold label in the four-style taxonomy.
                "style_id": None,
                "style": None,
            }
        )
    return records


def load_in_domain_blacklist(path: Path | None) -> set[str]:
    if path is None or not path.is_file():
        return set()
    return {
        text_key(row["text"])
        for row in read_jsonl(path)
        if isinstance(row.get("text"), str) and row["text"].strip()
    }


def sample_records(
    records: list[dict],
    size: int,
    rng: random.Random,
    forbidden: set[str],
) -> list[dict]:
    """Sample without exact duplicates or in-domain overlap."""

    candidates = list(records)
    rng.shuffle(candidates)
    selected = []
    for record in candidates:
        key = text_key(record["text"])
        if key in forbidden:
            continue
        forbidden.add(key)
        selected.append(record)
        if len(selected) == size:
            return selected
    raise RuntimeError(f"Requested {size} records but found only {len(selected)} usable rows")


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[3]
    resource_root = repo_root / "resource" / "vietnamese"
    data_root = repo_root / "data" / "vietnamese"
    default_master = data_root / "master_dataset.jsonl"
    if not default_master.is_file():
        default_master = data_root / "master_data.jsonl"

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--vietnews-dir",
        type=Path,
        default=resource_root / "vietnews-master" / "data" / "test_tokenized",
    )
    parser.add_argument(
        "--wikilingua-file",
        type=Path,
        default=resource_root / "wikilingua" / "test.json",
    )
    parser.add_argument("--in-domain", type=Path, default=default_master)
    parser.add_argument("--output-dir", type=Path, default=data_root / "ood")
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.samples < 1:
        raise ValueError("--samples must be positive")
    if not args.vietnews_dir.is_dir():
        raise FileNotFoundError(f"VietNews test directory not found: {args.vietnews_dir}")
    if not args.wikilingua_file.is_file():
        raise FileNotFoundError(f"WikiLingua test file not found: {args.wikilingua_file}")

    rng = random.Random(args.seed)
    forbidden = load_in_domain_blacklist(args.in_domain)
    in_domain_count = len(forbidden)

    vietnews = sample_records(
        load_vietnews(args.vietnews_dir), args.samples, rng, forbidden
    )
    wikilingua = sample_records(
        load_wikilingua(args.wikilingua_file), args.samples, rng, forbidden
    )

    vietnews_path = args.output_dir / "vietnews_test.jsonl"
    wikilingua_path = args.output_dir / "wikilingua_test.jsonl"
    write_jsonl(vietnews_path, vietnews)
    write_jsonl(wikilingua_path, wikilingua)

    print(f"In-domain texts excluded: {in_domain_count}")
    print(f"VietNews:   {len(vietnews)} -> {vietnews_path}")
    print(f"WikiLingua: {len(wikilingua)} -> {wikilingua_path}")


if __name__ == "__main__":
    main()
