
import os
import re
import csv
import json
import random

from tqdm import tqdm

# ──────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────

DATASET_ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "dataset")
OUTPUT_DIR   = os.path.join(os.path.dirname(__file__), "..", "..", "resource")

MAX_CONTEXT_TOKENS = 1024

SPLITS = ["train", "val", "test"]

STYLES = [
    "journalism",
    "editorial",
    "scientific",
    "administrative",
    "social_media",
]

STYLE_DISPLAY = {
    "journalism":     "Journalism",
    "editorial":      "Editorial",
    "scientific":     "Scientific",
    "administrative": "Administrative",
    "social_media":   "Social Media",
}

STYLE_STRUCTURE = {
    "journalism":     "Headline | Context | Details",
    "editorial":      "Claim | Evidence | Conclusion",
    "scientific":     "Problem | Analysis | Findings",
    "administrative": "Basis | Resolution | Implementation",
    "social_media":   "Situation | Development | Outcome",
}

# ── Utilities ─────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"\r\n", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def truncate_to_tokens(text: str, max_tokens: int = MAX_CONTEXT_TOKENS) -> str:
    tokens = text.split()
    if len(tokens) <= max_tokens:
        return text
    return " ".join(tokens[:max_tokens])


def make_record(source: str, summary: str, style_key: str, domain: str) -> dict | None:
    source  = clean_text(source)
    summary = clean_text(summary)
    if len(source) < 50 or len(summary) < 10:
        return None
    source = truncate_to_tokens(source, MAX_CONTEXT_TOKENS)

    gt_style     = STYLE_DISPLAY[style_key]
    gt_structure = STYLE_STRUCTURE[style_key]

    # Abstractor input: style + structure hint + source text
    abstract_input = (
        f"[Style: {gt_style}]\n"
        f"[Structure: {gt_structure}]\n\n"
        f"Source text:\n{source}"
    )

    return {
        "source_text":      source,
        "summary":          summary,
        "style_key":        style_key,
        "origin_style":     gt_style,
        "domain":           domain,
        "target_structure": gt_structure,
        # Downstream-ready split fields
        "abstract_input":   abstract_input,
        "abstract_output":  summary,
    }


# ── Per-split Dataset Loaders ─────────────────────────────────────────

def load_jsonl_split(path: str, desc: str) -> list[dict]:
    """Load raw records from a JSONL file, returning them as-is."""
    records = []
    if not os.path.isfile(path):
        print(f"  WARNING: {path} not found")
        return records
    with open(path, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc=f"  {desc}", leave=False):
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def load_xsum_split(split: str) -> list[dict]:
    # Fields: document, summary, id
    path = os.path.join(DATASET_ROOT, "xsum", f"{split}.jsonl")
    records = []
    for obj in load_jsonl_split(path, f"xsum/{split}"):
        rec = make_record(
            source=obj.get("document", ""),
            summary=obj.get("summary", ""),
            style_key="journalism",
            domain="xsum",
        )
        if rec:
            records.append(rec)
    return records


def load_debate_split(split: str) -> list[dict]:
    # Fields: Full-Document, Abstract (+ others)
    path = os.path.join(DATASET_ROOT, "debate", f"{split}.jsonl")
    records = []
    for obj in load_jsonl_split(path, f"debate/{split}"):
        rec = make_record(
            source=obj.get("Full-Document", ""),
            summary=obj.get("Abstract", ""),
            style_key="editorial",
            domain="debate",
        )
        if rec:
            records.append(rec)
    return records


def load_scitldr_split(split: str) -> list[dict]:
    # Fields: source (list[str]), target (list[str])
    path = os.path.join(DATASET_ROOT, "scitldr", f"{split}.jsonl")
    records = []
    for obj in load_jsonl_split(path, f"scitldr/{split}"):
        source = obj.get("source", [])
        target = obj.get("target", [])
        source_text  = " ".join(source) if isinstance(source, list) else str(source)
        summary_text = target[0] if isinstance(target, list) and target else str(target)
        rec = make_record(
            source=source_text,
            summary=summary_text,
            style_key="scientific",
            domain="scitldr",
        )
        if rec:
            records.append(rec)
    return records


def load_billsum_split(split: str) -> list[dict]:
    # Fields: text, summary, title
    path = os.path.join(DATASET_ROOT, "billsum", f"{split}.jsonl")
    records = []
    for obj in load_jsonl_split(path, f"billsum/{split}"):
        rec = make_record(
            source=obj.get("text", ""),
            summary=obj.get("summary", ""),
            style_key="administrative",
            domain="billsum",
        )
        if rec:
            records.append(rec)
    return records


def load_reddit_split(split: str) -> list[dict]:
    # Fields: prompt (SUBREDDIT/TITLE/POST header + body), label (human TLDR)
    path = os.path.join(DATASET_ROOT, "reddit", f"{split}.jsonl")
    records = []
    for obj in load_jsonl_split(path, f"reddit/{split}"):
        prompt = obj.get("prompt", "")
        post_match = re.search(r"POST:\s*(.*)", prompt, re.DOTALL)
        source_text = post_match.group(1) if post_match else prompt
        rec = make_record(
            source=source_text,
            summary=obj.get("label", ""),
            style_key="social_media",
            domain="reddit",
        )
        if rec:
            records.append(rec)
    return records


# ── Schema Validation ─────────────────────────────────────────────────

REQUIRED_FIELDS = [
    "source_text", "summary", "style_key", "origin_style",
    "domain", "target_structure", "abstract_input", "abstract_output",
]


def validate_master(path: str, n_check: int = 5) -> bool:
    if not os.path.isfile(path):
        print(f"  ✗ NOT FOUND: {path}")
        return False
    ok = True
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= n_check:
                break
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                print(f"  ✗ Row {i}: invalid JSON")
                ok = False
                continue
            for field in REQUIRED_FIELDS:
                if field not in rec:
                    print(f"  ✗ Row {i}: missing field '{field}'")
                    ok = False
    if ok:
        print(f"  ✓ {os.path.basename(path)}: schema valid")
    return ok


# ── Main ──────────────────────────────────────────────────────────────

def main():
    import argparse
    parser = argparse.ArgumentParser(
        description="Build master train/val/test JSONL files from 5 English datasets"
    )
    parser.add_argument(
        "--max-per-style", type=int, nargs=3, default=None,
        help="Hard cap per style per split — useful for balanced subsets (default: all)"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Load only 1 record per style per split for quick sanity check"
    )
    args = parser.parse_args()

    # cap = 1 if args.dry_run else args.max_per_style
    train, val, test = args.max_per_style
    cap ={
        'train': 1,
        'val': 1,
        'test': 1
    } if args.dry_run else {
        'train': train,
        'val': val,
        'test': test
    }

    if args.dry_run:
        print("=" * 60)
        print("*** DRY RUN — 1 record per style per split ***")
        print("=" * 60)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    LOADERS = [
        ("journalism     (XSum)",           load_xsum_split),
        ("editorial      (Debate)",          load_debate_split),
        ("scientific     (SciTLDR)",         load_scitldr_split),
        ("administrative (BillSum)",         load_billsum_split),
        ("social_media   (Webis-TLDR-17)",   load_reddit_split),
    ]

    split_records: dict[str, list[dict]] = {}

    # ── Step 1: Load all splits ───────────────────────────────────────
    for split in SPLITS:
        print("\n" + "=" * 60)
        print(f"Step 1: Loading '{split}' split")
        print("=" * 60)
        all_records: list[dict] = []
        for label, loader in LOADERS:
            recs = loader(split)
            if cap is not None:
                recs = recs[:cap[split]]
            print(f"  {label:<34s}: {len(recs):>6d} records")
            all_records.extend(recs)
        print(f"  {'TOTAL':<34s}: {len(all_records):>6d} records")
        split_records[split] = all_records

    # Check at least train has data
    if not split_records.get("train"):
        print("\nERROR: No records found for train split. Check dataset paths.")
        return

    # ── Step 2: Shuffle & Save ───────────────────────────────────────
    print("\n" + "=" * 60)
    print("Step 2: Shuffling and saving master split files")
    print("=" * 60)
    random.seed(42)

    output_paths = {}
    for split in SPLITS:
        records = split_records[split]
        if not records:
            print(f"  SKIP {split}: no records")
            continue
        random.shuffle(records)
        out_path = os.path.join(OUTPUT_DIR, f"master_{split}.jsonl")
        output_paths[split] = out_path
        with open(out_path, "w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"  Saved: {out_path}  ({len(records)} records)")

    # ── Step 3: Statistics ───────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Step 3: Dataset statistics")
    print("=" * 60)
    header = f"  {'Split':<6s}  {'Style':<20s}  {'Count':>6s}  {'Avg src tokens':>14s}  {'Avg sum tokens':>14s}"
    print(header)
    print("  " + "-" * 70)
    for split in SPLITS:
        records = split_records.get(split, [])
        for sk in STYLES:
            subset = [r for r in records if r["style_key"] == sk]
            if not subset:
                continue
            avg_src = sum(len(r["source_text"].split()) for r in subset) / len(subset)
            avg_sum = sum(len(r["summary"].split())      for r in subset) / len(subset)
            print(f"  {split:<6s}  {sk:<20s}  {len(subset):>6d}  {avg_src:>14.1f}  {avg_sum:>14.1f}")

    # ── Step 4: Validate ─────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Step 4: Schema validation")
    print("=" * 60)
    for split, path in output_paths.items():
        validate_master(path)

    # ── Step 5: Dry-run sample ───────────────────────────────────────
    if args.dry_run:
        print("\n" + "=" * 60)
        print("Step 5: [DRY RUN] Sample records (train)")
        print("=" * 60)
        for rec in split_records.get("train", [])[:3]:
            print(f"\n  style_key   : {rec['style_key']}")
            print(f"  domain      : {rec['domain']}")
            src_preview = rec["source_text"][:100].replace("\n", " ")
            sum_preview = rec["summary"][:100].replace("\n", " ")
            print(f"  source_text : {src_preview}...")
            print(f"  summary     : {sum_preview}...")

    print("\nDone.")


if __name__ == "__main__":
    main()