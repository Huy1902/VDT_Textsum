"""
convert_to_sharegpt.py
──────────────────────
Convert extractor_dataset & abstractor_dataset from the internal
OpenAI-messages format to ShareGPT format, ready for online fine-tuning
platforms (LLaMA-Factory, Unsloth, Axolotl, etc.).

ShareGPT schema
---------------
{
  "conversations": [
    {"from": "system",  "value": "..."},   # optional but recommended
    {"from": "human",   "value": "..."},
    {"from": "gpt",     "value": "..."}
  ],
  # optional metadata kept as top-level keys
  "style_key": "...",
  "domain":    "..."
}

Usage
-----
  python convert_to_sharegpt.py                    # convert both datasets
  python convert_to_sharegpt.py --dataset extractor
  python convert_to_sharegpt.py --dataset abstractor
  python convert_to_sharegpt.py --split train      # only train split
  python convert_to_sharegpt.py --output-dir sharegpt_data
"""

import os
import json
import argparse
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
MASTER   = BASE_DIR / "master_data"

DATASETS = {
    "extractor":  MASTER / "extractor_dataset",
    "abstractor": MASTER / "abstractor_dataset",
}

ROLE_MAP = {
    "system":    "system",
    "user":      "human",
    "assistant": "gpt",
}

# Metadata fields to preserve at the top level (if present)
META_KEYS = ("style_key", "domain", "similarity")
# ─────────────────────────────────────────────────────────────────────────────


def messages_to_sharegpt(record: dict) -> dict:
    """Convert one OpenAI-messages record → ShareGPT record."""
    raw_msgs = record.get("messages", [])
    conversations = []
    for msg in raw_msgs:
        role  = ROLE_MAP.get(msg["role"], msg["role"])
        value = msg["content"]
        conversations.append({"from": role, "value": value})

    out = {"conversations": conversations}
    # Preserve optional metadata fields
    for key in META_KEYS:
        if key in record:
            out[key] = record[key]
    return out


def convert_file(src: Path, dst: Path) -> int:
    """Convert a single JSONL file; return number of records written."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with src.open("r", encoding="utf-8") as fin, \
         dst.open("w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            sharegpt = messages_to_sharegpt(record)
            fout.write(json.dumps(sharegpt, ensure_ascii=False) + "\n")
            count += 1
    return count


def parse_args():
    p = argparse.ArgumentParser(
        description="Convert extractor/abstractor datasets → ShareGPT format"
    )
    p.add_argument(
        "--dataset", choices=["extractor", "abstractor", "both"],
        default="both",
        help="Which dataset to convert (default: both)",
    )
    p.add_argument(
        "--split", choices=["train", "val", "both"],
        default="both",
        help="Which split to convert (default: both)",
    )
    p.add_argument(
        "--output-dir", type=str,
        default=str(BASE_DIR / "sharegpt_data"),
        help="Root directory for ShareGPT output files",
    )
    return p.parse_args()


def main():
    args   = parse_args()
    out_root = Path(args.output_dir)

    datasets = (
        list(DATASETS.keys())
        if args.dataset == "both"
        else [args.dataset]
    )
    splits = (
        ["train", "val"]
        if args.split == "both"
        else [args.split]
    )

    print("=" * 60)
    print("  ShareGPT Converter")
    print(f"  Datasets : {datasets}")
    print(f"  Splits   : {splits}")
    print(f"  Output   : {out_root}")
    print("=" * 60)

    total_written = 0
    for ds_name in datasets:
        ds_dir = DATASETS[ds_name]
        for split in splits:
            src = ds_dir / f"{split}.jsonl"
            dst = out_root / ds_name / f"{split}.jsonl"

            if not src.exists():
                print(f"  [SKIP] {src} — not found")
                continue

            print(f"\n  Converting {ds_name}/{split} …")
            n = convert_file(src, dst)
            total_written += n
            print(f"    ✅  {n:,} records → {dst}")

            # Show a sample for verification
            with dst.open("r", encoding="utf-8") as f:
                sample = json.loads(f.readline())
            print(f"    Sample keys  : {list(sample.keys())}")
            print(f"    # turns      : {len(sample['conversations'])}")
            print(f"    Roles        : {[c['from'] for c in sample['conversations']]}")
            preview = sample["conversations"][-1]["value"][:120].replace("\n", " ")
            print(f"    Last turn    : {preview}…")

    print(f"\n{'=' * 60}")
    print(f"  Done — {total_written:,} total records written to {out_root}")
    print(f"{'=' * 60}")

    # Print usage tip
    print("""
  ─── How to use with online platforms ───────────────────────
  LLaMA-Factory  →  set dataset_info.json, format = "sharegpt"
  Unsloth        →  load with standardize_sharegpt_messages()
  Axolotl        →  type: sharegpt  in dataset config YAML
  ─────────────────────────────────────────────────────────────
""")


if __name__ == "__main__":
    main()
