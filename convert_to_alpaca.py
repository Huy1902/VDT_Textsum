"""
convert_to_alpaca.py
─────────────────────
Convert extractor_dataset & abstractor_dataset from the internal
OpenAI-messages format to Alpaca format, ready for online fine-tuning
platforms (LLaMA-Factory, Unsloth, Axolotl, etc.).

Alpaca schema
-------------
{
  "instruction": "<system prompt>",   # system message
  "input":       "<user message>",    # human turn
  "output":      "<assistant reply>", # what the model should generate
  # optional metadata
  "style_key": "...",
  "domain":    "..."
}

Note: Alpaca format assumes a single instruction-response pair.
For multi-turn conversations, use ShareGPT format instead.

Usage
-----
  python convert_to_alpaca.py                    # convert both datasets
  python convert_to_alpaca.py --dataset extractor
  python convert_to_alpaca.py --dataset abstractor
  python convert_to_alpaca.py --split train      # only train split
  python convert_to_alpaca.py --output-dir alpaca_data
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

# Metadata fields to preserve at the top level (if present)
META_KEYS = ("style_key", "domain", "similarity")
# ─────────────────────────────────────────────────────────────────────────────


def messages_to_alpaca(record: dict) -> dict:
    """Convert one OpenAI-messages record → Alpaca record.

    Mapping:
      system    → instruction
      user      → input
      assistant → output

    If there is no system turn, instruction is set to "".
    """
    raw_msgs = record.get("messages", [])
    instruction = ""
    user_input  = ""
    output      = ""

    for msg in raw_msgs:
        role    = msg.get("role", "")
        content = msg.get("content", "")
        if role == "system":
            instruction = content
        elif role == "user":
            user_input = content
        elif role == "assistant":
            output = content

    out = {
        "instruction": instruction,
        "input":       user_input,
        "output":      output,
    }
    # Preserve optional metadata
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
            record  = json.loads(line)
            alpaca  = messages_to_alpaca(record)

            # Skip records with empty output (no assistant turn)
            if not alpaca["output"]:
                continue

            fout.write(json.dumps(alpaca, ensure_ascii=False) + "\n")
            count += 1
    return count


def parse_args():
    p = argparse.ArgumentParser(
        description="Convert extractor/abstractor datasets → Alpaca format"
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
        default=str(BASE_DIR / "alpaca_data"),
        help="Root directory for Alpaca output files",
    )
    return p.parse_args()


def main():
    args     = parse_args()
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
    print("  Alpaca Converter")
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
            instr_preview = sample["instruction"][:80].replace("\n", " ")
            input_preview = sample["input"][:80].replace("\n", " ")
            out_preview   = sample["output"][:80].replace("\n", " ")
            print(f"    instruction  : {instr_preview}…")
            print(f"    input        : {input_preview}…")
            print(f"    output       : {out_preview}…")

    print(f"\n{'=' * 60}")
    print(f"  Done — {total_written:,} total records written to {out_root}")
    print(f"{'=' * 60}")

    # Print usage tip
    print("""
  ─── How to use with online platforms ────────────────────────
  LLaMA-Factory  →  set dataset_info.json, format = "alpaca"
  Unsloth        →  standardize_data(alpaca=True)
  Axolotl        →  type: alpaca  in dataset config YAML
  ─────────────────────────────────────────────────────────────
""")


if __name__ == "__main__":
    main()
