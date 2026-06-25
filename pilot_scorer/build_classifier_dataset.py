"""
build_classifier_dataset.py — Build 5-class Vietnamese Style Classification Dataset
=====================================================================================
Replaces prepare_data.py and prepare_v2.py (which relied on web crawling).
All data comes from LOCAL sources only — no network requests.

5 classes:
  1. báo_chí       — ViMs dataset (news articles, .txt format)
  2. hành_chính    — legal_100_summarization.jsonl (legal/admin documents)
  3. chính_luận    — functional_styles.jsonl (style="chính luận")
  4. khoa_học      — functional_styles.jsonl (style="khoa học")
  5. mạng_xã_hội   — raw_data/DỮ LIỆU MẠNG XÃ HỘI/ (.docx files)

Output:
  pilot_scorer/dataset_v2/data_v5.jsonl   (merged, shuffled)
  pilot_scorer/data/train.jsonl
  pilot_scorer/data/val.jsonl
  pilot_scorer/data/test.jsonl

Usage:
    python build_classifier_dataset.py            # full run
    python build_classifier_dataset.py --dry-run  # quick sanity check
    python build_classifier_dataset.py --per-class 300  # custom size
"""

import os
import re
import sys
import json
import glob
import random
import hashlib
import argparse
from datetime import datetime, timezone
from collections import Counter

# ── Config ──
SEED = 42

DATASET_DIR  = os.path.join(os.path.dirname(__file__), "..", "dataset")
OUTPUT_DIR   = os.path.join(os.path.dirname(__file__), "dataset_v2")
SPLITS_DIR   = os.path.join(os.path.dirname(__file__), "data")

# Source paths
FUNCTIONAL_STYLES_PATH = os.path.join(DATASET_DIR, "functional_styles.jsonl")
LEGAL_PATH             = os.path.join(DATASET_DIR, "legal_100_summarization.jsonl")
VIMS_ORIGINAL_DIR      = os.path.join(
    DATASET_DIR, "ViMs-Dataset-master", "ViMs", "ViMs", "original"
)
SOCIAL_DOCX_DIR = os.path.join(DATASET_DIR, "raw_data", "DỮ LIỆU MẠNG XÃ HỘI")

# Labels (Vietnamese, consistent with SFT pipeline)
LABEL_NEWS    = "báo_chí"
LABEL_ADMIN   = "hành_chính"
LABEL_OPINION = "chính_luận"
LABEL_SCIENCE = "khoa_học"
LABEL_SOCIAL  = "mạng_xã_hội"

ALL_LABELS = [LABEL_NEWS, LABEL_ADMIN, LABEL_OPINION, LABEL_SCIENCE, LABEL_SOCIAL]

# Text quality filters
MIN_CHAR = 80
MAX_CHAR = 12000

# Per-class sample cap (balanced dataset)
DEFAULT_PER_CLASS = 500

# Train/Val/Test split ratios
TRAIN_RATIO = 0.80
VAL_RATIO   = 0.10
TEST_RATIO  = 0.10


# ── Utilities ──

def set_seed(seed: int):
    random.seed(seed)


def clean_text(text: str) -> str:
    """Normalize whitespace and strip."""
    if not text:
        return ""
    text = re.sub(r"\r\n", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def text_hash(text: str) -> str:
    """SHA256 prefix for dedup."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:20]


def deduplicate(records: list[dict]) -> list[dict]:
    """Remove exact duplicates by text hash."""
    seen, out = set(), []
    for r in records:
        h = text_hash(r["text"])
        if h not in seen:
            seen.add(h)
            out.append(r)
    return out


def quality_filter(text: str) -> bool:
    """Return True if text passes quality gates."""
    if len(text) < MIN_CHAR:
        return False
    # Reject if >50% non-Vietnamese characters (encoding garbage)
    viet_chars = sum(1 for c in text if "\u00C0" <= c <= "\u1EFF" or c.isalpha())
    if len(text) > 0 and viet_chars / len(text) < 0.05:
        return False
    return True


def cap_text(text: str) -> str:
    if len(text) > MAX_CHAR:
        return text[:MAX_CHAR]
    return text


# ── Loaders ──

def load_functional_styles(style_filter: str) -> list[dict]:
    """
    Load functional_styles.jsonl for a specific style.
    Fields: text, style
    """
    if not os.path.exists(FUNCTIONAL_STYLES_PATH):
        print(f"  ERROR: Not found: {FUNCTIONAL_STYLES_PATH}")
        sys.exit(1)

    records = []
    with open(FUNCTIONAL_STYLES_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            # Support both 'style' and 'label' fields
            style = obj.get("style", obj.get("label", "")).strip()
            if style != style_filter:
                continue
            text = clean_text(obj.get("text", ""))
            text = cap_text(text)
            if not quality_filter(text):
                continue
            records.append({
                "text":   text,
                "label":  style_filter.replace(" ", "_"),
                "source": "functional_styles.jsonl",
                "length": len(text),
            })
    return records


def load_legal() -> list[dict]:
    """
    Load legal_100_summarization.jsonl.
    Uses 'content' field (full legal/admin text).
    """
    if not os.path.exists(LEGAL_PATH):
        print(f"  ERROR: Not found: {LEGAL_PATH}")
        sys.exit(1)

    records = []
    with open(LEGAL_PATH, encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            text = clean_text(obj.get("content", ""))
            text = cap_text(text)
            if not quality_filter(text):
                continue
            records.append({
                "text":   text,
                "label":  LABEL_ADMIN,
                "source": "legal_100_summarization",
                "length": len(text),
            })
    return records


def _parse_vims_txt(filepath: str) -> str:
    """Extract the 'Content:' section from a ViMs .txt article file."""
    with open(filepath, encoding="utf-8", errors="replace") as f:
        raw = f.read()
    # ViMs format: header fields then "Content:\n\n<body>"
    parts = re.split(r"Content:\r?\n", raw, maxsplit=1)
    if len(parts) > 1:
        content = parts[1].strip()
    else:
        # Fallback: skip first 6 lines (metadata) and take rest
        lines = raw.splitlines()
        content = "\n".join(lines[6:]).strip()
    return content


def load_vims(max_files: int = None) -> list[dict]:
    """
    Load news articles from ViMs dataset.
    Structure: original/Cluster_NNN/original/<1-10>.txt
    """
    if not os.path.isdir(VIMS_ORIGINAL_DIR):
        print(f"  ERROR: ViMs directory not found: {VIMS_ORIGINAL_DIR}")
        sys.exit(1)

    txt_files = sorted(
        glob.glob(os.path.join(VIMS_ORIGINAL_DIR, "Cluster_*", "original", "*.txt"))
    )
    if not txt_files:
        print("  ERROR: No .txt files found in ViMs dataset.")
        sys.exit(1)

    random.shuffle(txt_files)
    if max_files is not None:
        txt_files = txt_files[:max_files]

    records = []
    for fp in txt_files:
        content = _parse_vims_txt(fp)
        content = clean_text(content)
        content = cap_text(content)
        if not quality_filter(content):
            continue
        records.append({
            "text":   content,
            "label":  LABEL_NEWS,
            "source": "ViMs",
            "length": len(content),
        })
    return records


def _read_docx(filepath: str) -> str:
    """Extract text from a .docx file using python-docx."""
    try:
        from docx import Document
        doc = Document(filepath)
        parts = []
        for p in doc.paragraphs:
            if p.text.strip():
                parts.append(p.text.strip())
        # Also extract table cells
        for tbl in doc.tables:
            for row in tbl.rows:
                for cell in row.cells:
                    if cell.text.strip():
                        parts.append(cell.text.strip())
        return "\n".join(parts)
    except Exception as e:
        return ""


def load_social_media(max_files: int = None) -> list[dict]:
    """
    Load social media texts from .docx files.
    Source: dataset/raw_data/DỮ LIỆU MẠNG XÃ HỘI/*.docx
    """
    if not os.path.isdir(SOCIAL_DOCX_DIR):
        print(f"  ERROR: Social media directory not found: {SOCIAL_DOCX_DIR}")
        sys.exit(1)

    try:
        from docx import Document  # noqa: F401
    except ImportError:
        print("  ERROR: python-docx not installed. Run: pip install python-docx")
        sys.exit(1)

    docx_files = sorted(glob.glob(os.path.join(SOCIAL_DOCX_DIR, "*.docx")))
    if not docx_files:
        print("  ERROR: No .docx files found.")
        sys.exit(1)

    random.shuffle(docx_files)
    if max_files is not None:
        docx_files = docx_files[:max_files]

    records = []
    for fp in docx_files:
        text = _read_docx(fp)
        text = clean_text(text)
        text = cap_text(text)
        if not quality_filter(text):
            continue
        records.append({
            "text":   text,
            "label":  LABEL_SOCIAL,
            "source": "mxh_docx",
            "length": len(text),
        })
    return records


# ── Main ──

def main():
    parser = argparse.ArgumentParser(description="Build 5-class style classifier dataset")
    parser.add_argument("--dry-run", action="store_true",
                        help="Fast sanity check: 10 samples/class, no full scan")
    parser.add_argument("--per-class", type=int, default=DEFAULT_PER_CLASS,
                        help=f"Max samples per class (default: {DEFAULT_PER_CLASS})")
    args = parser.parse_args()

    if args.dry_run:
        args.per_class = 10

    set_seed(SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(SPLITS_DIR, exist_ok=True)

    print("=" * 64)
    print(f"5-Class Style Dataset Builder{'  [DRY-RUN]' if args.dry_run else ''}")
    print("=" * 64)
    print(f"  Per-class cap: {args.per_class}")
    print(f"  Sources: functional_styles + ViMs + legal + social_docx")

    # ── 1. Load all sources ──
    print(f"\n[1/5] Loading chính luận from functional_styles.jsonl...")
    opinion_recs = load_functional_styles("chính luận")
    print(f"  Loaded {len(opinion_recs)} records")

    print(f"\n[2/5] Loading khoa học from functional_styles.jsonl...")
    science_recs = load_functional_styles("khoa học")
    print(f"  Loaded {len(science_recs)} records")

    print(f"\n[3/5] Loading hành chính from legal_100_summarization.jsonl...")
    admin_recs = load_legal()
    print(f"  Loaded {len(admin_recs)} records")

    vims_max = args.per_class * 5 if not args.dry_run else 50
    print(f"\n[4/5] Loading báo chí from ViMs ({vims_max} files scanned)...")
    news_recs = load_vims(max_files=vims_max)
    print(f"  Loaded {len(news_recs)} records")

    social_max = None if not args.dry_run else 30
    print(f"\n[5/5] Loading mạng xã hội from .docx files...")
    social_recs = load_social_media(max_files=social_max)
    print(f"  Loaded {len(social_recs)} records")

    # ── 2. Dedup + subsample ──
    print("\n[Dedup + Subsample]")
    all_classes = {
        LABEL_OPINION: opinion_recs,
        LABEL_SCIENCE:  science_recs,
        LABEL_ADMIN:    admin_recs,
        LABEL_NEWS:     news_recs,
        LABEL_SOCIAL:   social_recs,
    }

    final_records = []
    for label, recs in all_classes.items():
        deduped = deduplicate(recs)
        random.shuffle(deduped)
        sampled = deduped[: args.per_class]
        print(f"  {label}: {len(recs)} raw → {len(deduped)} unique → {len(sampled)} sampled")
        final_records.extend(sampled)

    random.shuffle(final_records)
    print(f"\n  Total records: {len(final_records)}")
    dist = Counter(r["label"] for r in final_records)
    for lbl in ALL_LABELS:
        print(f"    {lbl}: {dist.get(lbl, 0)}")

    # ── 3. Save merged JSONL ──
    out_path = os.path.join(OUTPUT_DIR, "data_v5.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for r in final_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\n  Saved merged dataset → {out_path}")

    # ── 4. Train/Val/Test splits (stratified per class) ──
    print("\n[Train/Val/Test Split]")
    train_set, val_set, test_set = [], [], []

    by_class: dict[str, list] = {}
    for r in final_records:
        by_class.setdefault(r["label"], []).append(r)

    for label in ALL_LABELS:
        pool = by_class.get(label, [])
        random.shuffle(pool)
        n = len(pool)
        n_test = max(1, round(n * TEST_RATIO))
        n_val  = max(1, round(n * VAL_RATIO))
        n_train = n - n_val - n_test
        test_set.extend(pool[:n_test])
        val_set.extend(pool[n_test: n_test + n_val])
        train_set.extend(pool[n_test + n_val:])

    random.shuffle(train_set)
    random.shuffle(val_set)
    random.shuffle(test_set)

    for split_name, split_data in [("train", train_set), ("val", val_set), ("test", test_set)]:
        path = os.path.join(SPLITS_DIR, f"{split_name}.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for r in split_data:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        counts = Counter(r["label"] for r in split_data)
        print(f"  {split_name}: {len(split_data)} records — {dict(counts)}")

    # ── 5. Manifest ──
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "per_class_cap": args.per_class,
        "total_records": len(final_records),
        "train_count": len(train_set),
        "val_count": len(val_set),
        "test_count": len(test_set),
        "class_distribution": dict(dist),
        "label_list": ALL_LABELS,
        "sources": {
            LABEL_OPINION: "dataset/functional_styles.jsonl (style=chính luận)",
            LABEL_SCIENCE:  "dataset/functional_styles.jsonl (style=khoa học)",
            LABEL_ADMIN:    "dataset/legal_100_summarization.jsonl",
            LABEL_NEWS:     "dataset/ViMs-Dataset-master (news articles)",
            LABEL_SOCIAL:   "dataset/raw_data/DỮ LIỆU MẠNG XÃ HỘI (.docx)",
        },
    }
    manifest_path = os.path.join(OUTPUT_DIR, "dataset_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"\n  Manifest saved → {manifest_path}")

    print("\n" + "=" * 64)
    print(f"✅ Done! data_v5.jsonl: {len(final_records)} records.")
    print(f"   Next: python finetune_classifier.py --dry-run")
    print("=" * 64)

    if args.dry_run:
        print("⚡ This was a dry-run. Re-run without --dry-run for full dataset.")


if __name__ == "__main__":
    main()
