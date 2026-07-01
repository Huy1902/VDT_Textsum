"""
split_master_dataset.py
────────────────────────
Reads master_data/master_dataset.jsonl and produces three task-specific
datasets, each with a stratified train / val split.

Output (written to master_data/):
  classifier_dataset/
    train.jsonl   {"text": ..., "label": int}
    val.jsonl
  extractor_dataset/
    train.jsonl   ChatML messages for Qwen2.5-0.5B extractor SFT
    val.jsonl
  abstractor_dataset/
    train.jsonl   ChatML messages for Qwen2.5-0.5B abstractor SFT + GRPO
    val.jsonl

Label map (Dataset 1):
  0 = Báo chí     1 = Chính luận   2 = Khoa học
  3 = Hành chính  4 = Sinh hoạt

Usage:
  python split_master_dataset.py                      # default 90/10 split
  python split_master_dataset.py --val-ratio 0.15
  python split_master_dataset.py --input path/to/custom_master.jsonl
"""

import os
import json
import random
import argparse
from collections import defaultdict

# ──────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────

DEFAULT_INPUT  = os.path.join(os.path.dirname(__file__), "master_data", "master_dataset.jsonl")
OUTPUT_ROOT    = os.path.join(os.path.dirname(__file__), "master_data")

# Classifier integer labels
LABEL_MAP: dict[str, int] = {
    "báo_chí":    0,
    "chính_luận": 1,
    "khoa_học":   2,
    "hành_chính": 3,
    "sinh_hoạt":  4,
}
LABEL_NAMES = {v: k for k, v in LABEL_MAP.items()}

# ──────────────────────────────────────────────────────────────────────
# Prompt Templates
# ──────────────────────────────────────────────────────────────────────

EXTRACTOR_SYSTEM = (
    "Bạn là một mô hình AI chuyên trích xuất thông tin tiếng Việt. "
    "Nhiệm vụ của bạn là xác định chuỗi cấu trúc dựa trên văn phong được yêu cầu, "
    "sau đó trích xuất 2-3 câu then chốt nhất từ văn bản gốc."
)

ABSTRACTOR_SYSTEM = (
    "Bạn là một mô hình AI chuyên tóm tắt văn bản tiếng Việt. "
    "Bạn phải viết bản tóm tắt trừu tượng tuân thủ nghiêm ngặt chuỗi cấu trúc được yêu cầu, "
    "sử dụng thông tin từ bản kế hoạch <plan> và văn bản gốc."
)


# ──────────────────────────────────────────────────────────────────────
# Record Formatters
# ──────────────────────────────────────────────────────────────────────

def make_classifier_record(rec: dict) -> list[dict]:
    """{"text": text, "label": int} for both source_text and abstractive_summary"""
    label = LABEL_MAP.get(rec.get("style_key", ""))
    if label is None:
        return []
    
    records = []
    if "source_text" in rec and rec["source_text"].strip():
        records.append({
            "text":  rec["source_text"],
            "label": label,
        })
    if "abstractive_summary" in rec and rec["abstractive_summary"].strip():
        # Clean up the structural tags from the summary to train on natural text
        # similar to what the model will output during GRPO evaluation
        summary = rec["abstractive_summary"]
        import re
        inner = re.search(r"<summary>(.*?)</summary>", summary, re.DOTALL)
        if inner:
            summary = inner.group(1)
        # Strip [Label]: markers
        summary = re.sub(r"^\[[^\]]+\]\s*:?\s*", "", summary, flags=re.MULTILINE).strip()
        if summary:
            records.append({
                "text": summary,
                "label": label,
            })
    return records


def make_extractor_record(rec: dict) -> dict | None:
    """
    ChatML for the Extractor model.
    User: [Văn phong] + source text
    Assistant: [Cấu trúc] + <plan> block
    """
    origin_style  = rec.get("origin_style", "")
    target_struct = rec.get("target_structure", "")
    source_text   = rec.get("source_text", "")
    key_sentences = rec.get("key_sentences", "")

    if not all([origin_style, target_struct, source_text, key_sentences]):
        return None

    user_content = (
        f"[Văn phong: {origin_style}]\n\n"
        f"Văn bản gốc:\n{source_text}"
    )
    assistant_content = (
        f"[Cấu trúc: {target_struct}]\n\n"
        f"{key_sentences}"
    )

    return {
        "messages": [
            {"role": "system",    "content": EXTRACTOR_SYSTEM},
            {"role": "user",      "content": user_content},
            {"role": "assistant", "content": assistant_content},
        ],
        # metadata (dropped by SFTTrainer, useful for debugging)
        "style_key": rec.get("style_key"),
        "domain":    rec.get("domain"),
        "similarity": rec.get("similarity", 0.0),
    }


def make_abstractor_record(rec: dict) -> dict | None:
    """
    ChatML for the Abstractor model.
    User: style + structure + <plan> + source text
    Assistant: <summary> block with structural tags
    """
    origin_style     = rec.get("origin_style", "")
    target_struct    = rec.get("target_structure", "")
    key_sentences    = rec.get("key_sentences", "")
    source_text      = rec.get("source_text", "")
    abst_summary     = rec.get("abstractive_summary", "")

    if not all([origin_style, target_struct, key_sentences, source_text, abst_summary]):
        return None

    user_content = (
        f"[Văn phong: {origin_style}]\n"
        f"[Cấu trúc: {target_struct}]\n\n"
        f"{key_sentences}\n\n"
        f"Văn bản gốc:\n{source_text}"
    )

    return {
        "messages": [
            {"role": "system",    "content": ABSTRACTOR_SYSTEM},
            {"role": "user",      "content": user_content},
            {"role": "assistant", "content": abst_summary},
        ],
        # metadata
        "style_key":  rec.get("style_key"),
        "domain":     rec.get("domain"),
        "similarity": rec.get("similarity", 0.0),
    }


# ──────────────────────────────────────────────────────────────────────
# Stratified Split
# ──────────────────────────────────────────────────────────────────────

def stratified_split(
    records: list[dict],
    key_fn,           # fn(record) → stratum label (str/int)
    val_ratio: float = 0.10,
    seed: int = 42,
) -> tuple[list[dict], list[dict]]:
    """
    Stratified train/val split.
    Ensures each stratum keeps at least 1 sample in val if size >= 2.
    """
    rng = random.Random(seed)

    buckets: dict = defaultdict(list)
    for rec in records:
        buckets[key_fn(rec)].append(rec)

    train, val = [], []
    for stratum, items in buckets.items():
        rng.shuffle(items)
        n_val = max(1, round(len(items) * val_ratio)) if len(items) >= 2 else 0
        val.extend(items[:n_val])
        train.extend(items[n_val:])

    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


# ──────────────────────────────────────────────────────────────────────
# I/O Helpers
# ──────────────────────────────────────────────────────────────────────

def save_jsonl(records: list[dict], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load_master(path: str) -> list[dict]:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


# ──────────────────────────────────────────────────────────────────────
# Validation
# ──────────────────────────────────────────────────────────────────────

def validate_split(train_path: str, val_path: str, name: str) -> None:
    for split, path in [("train", train_path), ("val", val_path)]:
        if not os.path.isfile(path):
            print(f"  ✗ {name}/{split}: NOT FOUND")
            continue
        with open(path, "r", encoding="utf-8") as f:
            lines = [l for l in f if l.strip()]
        print(f"  ✓ {name}/{split}: {len(lines)} records → {path}")


# ──────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Split master_dataset.jsonl into 3 task-specific datasets"
    )
    parser.add_argument(
        "--input", default=DEFAULT_INPUT,
        help=f"Path to master_dataset.jsonl (default: {DEFAULT_INPUT})"
    )
    parser.add_argument(
        "--val-ratio", type=float, default=0.10,
        help="Fraction of records for validation set (default: 0.10)"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility (default: 42)"
    )
    args = parser.parse_args()

    # ── Load ─────────────────────────────────────────────────────────
    print("=" * 60)
    print(f"Loading: {args.input}")
    print("=" * 60)
    if not os.path.isfile(args.input):
        print(f"ERROR: master dataset not found at {args.input}")
        return

    master = load_master(args.input)
    print(f"  Total records: {len(master)}")

    # Style distribution
    style_counts: dict[str, int] = defaultdict(int)
    for r in master:
        style_counts[r.get("style_key", "unknown")] += 1
    print("\n  Style distribution:")
    for sk, cnt in sorted(style_counts.items()):
        label = LABEL_MAP.get(sk, "?")
        print(f"    [{label}] {sk:<16s}: {cnt}")

    # ── Dataset 1: Classifier ─────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Dataset 1: Classifier  (text → integer label)")
    print("=" * 60)
    clf_records = []
    for m in master:
        clf_records.extend(make_classifier_record(m))
    clf_train, clf_val = stratified_split(
        clf_records,
        key_fn=lambda r: r["label"],
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    clf_dir = os.path.join(OUTPUT_ROOT, "classifier_dataset")
    save_jsonl(clf_train, os.path.join(clf_dir, "train.jsonl"))
    save_jsonl(clf_val,   os.path.join(clf_dir, "val.jsonl"))

    print(f"  Formatted: {len(clf_records)} / {len(master)}")
    print(f"  Train: {len(clf_train)}  |  Val: {len(clf_val)}")
    print("\n  Val label distribution:")
    val_label_counts: dict[int, int] = defaultdict(int)
    for r in clf_val:
        val_label_counts[r["label"]] += 1
    for lbl in sorted(val_label_counts):
        print(f"    [{lbl}] {LABEL_NAMES.get(lbl, '?'):<16s}: {val_label_counts[lbl]}")

    # ── Dataset 2: Extractor ──────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Dataset 2: Extractor  (source → structure + <plan>)")
    print("=" * 60)
    ext_records = [r for r in (make_extractor_record(m) for m in master) if r]
    ext_train, ext_val = stratified_split(
        ext_records,
        key_fn=lambda r: r["style_key"],
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    ext_dir = os.path.join(OUTPUT_ROOT, "extractor_dataset")
    save_jsonl(ext_train, os.path.join(ext_dir, "train.jsonl"))
    save_jsonl(ext_val,   os.path.join(ext_dir, "val.jsonl"))

    print(f"  Formatted: {len(ext_records)} / {len(master)}")
    print(f"  Train: {len(ext_train)}  |  Val: {len(ext_val)}")

    # ── Dataset 3: Abstractor ─────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Dataset 3: Abstractor  (style + structure + plan + source → <summary>)")
    print("=" * 60)
    abs_records = [r for r in (make_abstractor_record(m) for m in master) if r]
    abs_train, abs_val = stratified_split(
        abs_records,
        key_fn=lambda r: r["style_key"],
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    abs_dir = os.path.join(OUTPUT_ROOT, "abstractor_dataset")
    save_jsonl(abs_train, os.path.join(abs_dir, "train.jsonl"))
    save_jsonl(abs_val,   os.path.join(abs_dir, "val.jsonl"))

    print(f"  Formatted: {len(abs_records)} / {len(master)}")
    print(f"  Train: {len(abs_train)}  |  Val: {len(abs_val)}")

    # ── Summary ───────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Output files")
    print("=" * 60)
    for name, d in [
        ("classifier", clf_dir),
        ("extractor",  ext_dir),
        ("abstractor", abs_dir),
    ]:
        validate_split(
            os.path.join(d, "train.jsonl"),
            os.path.join(d, "val.jsonl"),
            name,
        )

    # ── Spot-check one record from each dataset ───────────────────────
    print("\n" + "=" * 60)
    print("Spot-check: first val record (user turn only)")
    print("=" * 60)

    def _preview(path: str, is_chat: bool) -> None:
        if not os.path.isfile(path):
            print(f"  (file not found: {path})")
            return
        with open(path, "r", encoding="utf-8") as f:
            first_line = f.readline().strip()
        if not first_line:
            print("  (empty — val set has 0 records for this split size)")
            return
        rec = json.loads(first_line)
        if is_chat:
            user_turn = rec["messages"][1]["content"]
            asst_turn = rec["messages"][2]["content"]
            print(f"  USER  : {user_turn[:120].replace(chr(10), ' ')}...")
            print(f"  ASST  : {asst_turn[:120].replace(chr(10), ' ')}...")
        else:
            print(f"  text  : {str(rec.get('text',''))[:100]}...")
            print(f"  label : {rec.get('label')}  ({LABEL_NAMES.get(rec.get('label'), '?')})")

    print("\n  [Classifier val]")
    _preview(os.path.join(clf_dir, "val.jsonl"), is_chat=False)
    print("\n  [Extractor val]")
    _preview(os.path.join(ext_dir, "val.jsonl"), is_chat=True)
    print("\n  [Abstractor val]")
    _preview(os.path.join(abs_dir, "val.jsonl"), is_chat=True)

    print("\nDone.")


if __name__ == "__main__":
    main()
