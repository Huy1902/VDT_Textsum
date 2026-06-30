"""
test_qualitative.py
────────────────────
Qualitative inspection of the Extractor and Abstractor models
side-by-side with ground truth from master_dataset.jsonl.

Shows, for each val sample:
  ─ Source text (truncated)
  ─ GT style / structure / key_sentences / abstractive_summary
  ─ Extractor raw output  → parsed [Cấu trúc] + key sentences
  ─ Abstractor raw output → final summary

Lets you quickly spot:
  • Does the extractor produce the correct structure tag?
  • Are the key sentences actually in the source text?
  • Is the abstractor's summary grounded in the plan?

Usage:
  python test_qualitative.py                        # 10 random val samples
  python test_qualitative.py --num-samples 5 --style báo_chí
  python test_qualitative.py --load-in-4bit --seed 123
  python test_qualitative.py --extractor-only       # skip abstractor (faster)
  python test_qualitative.py --source-text "Văn bản tùy ý ở đây..."
"""

import os, re, json, random, argparse
from collections import defaultdict

import torch
from inference_pipeline import (
    DEFAULT_CLASSIFIER_PATH,
    DEFAULT_EXTRACTOR_PATH,
    DEFAULT_ABSTRACTOR_PATH,
    load_classifier, load_causal_lm,
    run_classifier, run_extractor, run_abstractor,
    strip_thinking, parse_extractor_output,
    naturalize_summary,
    LABEL_MAP, _LABEL_TO_STYLE_KEY,
)

BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
MASTER_JSONL = os.path.join(BASE_DIR, "master_data", "master_dataset.jsonl")

STYLE_LABEL_MAP = {
    "báo_chí": 0, "chính_luận": 1, "khoa_học": 2,
    "hành_chính": 3, "sinh_hoạt": 4,
}


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def load_val(path: str, val_ratio=0.10, seed=42) -> list[dict]:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            l = line.strip()
            if l:
                records.append(json.loads(l))

    rng = random.Random(seed)
    buckets: dict[str, list] = defaultdict(list)
    for r in records:
        buckets[r.get("style_key", "unknown")].append(r)
    val = []
    for items in buckets.values():
        rng.shuffle(items)
        n_val = max(1, round(len(items) * val_ratio)) if len(items) >= 2 else 0
        val.extend(items[:n_val])
    rng.shuffle(val)
    return val


def print_separator(char="─", width=72):
    print(char * width)


def truncate(text: str, n=300) -> str:
    return text[:n] + ("…" if len(text) > n else "")


def highlight_sentences_in_source(source: str, sentences: str) -> str:
    """Show which extracted sentences appear verbatim in the source."""
    found, missing = [], []
    for sent in sentences.split("\n"):
        sent = sent.strip()
        if not sent:
            continue
        if sent in source:
            found.append(f"  ✓ {sent}")
        else:
            missing.append(f"  ✗ {sent}  ← NOT verbatim")
    return "\n".join(found + missing)


# ─────────────────────────────────────────────────────────────────────────────
# Core test loop
# ─────────────────────────────────────────────────────────────────────────────

def run_qualitative(
    records: list[dict],
    clf_model, clf_tok,
    ext_model, ext_tok,
    abs_model, abs_tok,
    device: str,
    extractor_only: bool = False,
):
    for i, rec in enumerate(records):
        source        = rec["source_text"]
        gt_style_key  = rec.get("style_key", "?")
        gt_origin     = rec.get("origin_style", "?")
        gt_struct     = rec.get("target_structure", "?")
        gt_plan       = rec.get("key_sentences", "")
        gt_summary    = rec.get("abstractive_summary", "")

        print_separator("═")
        print(f"  SAMPLE {i+1}/{len(records)}  │  GT style: {gt_style_key}")
        print_separator("═")

        # ── Source ────────────────────────────────────────────────────
        print("\n📄 SOURCE TEXT")
        print(truncate(source, 400))

        # ── Ground truth ──────────────────────────────────────────────
        print("\n🏷️  GROUND TRUTH")
        print(f"  Style      : {gt_origin} ({gt_style_key})")
        print(f"  Structure  : {gt_struct}")
        print(f"  Key sents  : {truncate(gt_plan, 250)}")
        if not extractor_only:
            print(f"  Summary    : {truncate(gt_summary, 250)}")

        # ── Stage 1: Classifier ───────────────────────────────────────
        print("\n🔵 STAGE 1 — CLASSIFIER")
        label_id, label_name, style_key = run_classifier(
            source, clf_model, clf_tok, device
        )
        clf_correct = (style_key == gt_style_key)
        print(f"  Predicted  : {label_name} ({style_key})  {'✓' if clf_correct else '✗ WRONG'}")

        # ── Stage 2: Extractor ────────────────────────────────────────
        print("\n🟡 STAGE 2 — EXTRACTOR")
        print(f"  Input [Văn phong]: {label_name}")

        structure, key_sentences = run_extractor(
            source, label_name, ext_model, ext_tok, device
        )

        struct_correct = (structure.strip().lower() == gt_struct.strip().lower())
        print(f"  [Cấu trúc] tag  : {structure or '(not found)'}  "
              f"{'✓' if struct_correct else f'✗  (GT: {gt_struct})'}")
        print(f"  Key sentences   :")
        print(highlight_sentences_in_source(source, key_sentences))

        if extractor_only:
            print()
            continue

        # ── Stage 3: Abstractor ───────────────────────────────────────
        print("\n🟢 STAGE 3 — ABSTRACTOR")
        print(f"  Input [Cấu trúc]: {structure or gt_struct}")
        print(f"  Input plan      : {truncate(key_sentences, 150)}")

        _, summary = run_abstractor(
            source, label_name, structure, key_sentences,
            abs_model, abs_tok, device,
        )

        print(f"  Generated summary (structured \u2014 for GRPO/eval):")
        for line in summary.split("\n"):
            print(f"    {line}")

        natural = naturalize_summary(summary)
        print(f"\n  Generated summary (naturalized \u2014 for end users):")
        print(f"    {natural}")

        print(f"\n  GT summary:")
        print(f"    {truncate(gt_summary, 250)}")
        print()


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Qualitative inspection of Extractor and Abstractor"
    )
    # Input
    g = p.add_mutually_exclusive_group()
    g.add_argument("--source-text",  type=str, default=None,
                   help="Single raw text to run through the pipeline")
    g.add_argument("--master-file",  type=str, default=MASTER_JSONL,
                   help="master_dataset.jsonl to draw val samples from")

    p.add_argument("--num-samples",  type=int, default=10,
                   help="Number of val samples to test (default: 10)")
    p.add_argument("--style",        type=str, default=None,
                   choices=list(STYLE_LABEL_MAP.keys()),
                   help="Filter samples to a specific style_key")
    p.add_argument("--val-ratio",    type=float, default=0.10)
    p.add_argument("--seed",         type=int, default=42)

    # Models
    p.add_argument("--classifier-path", type=str, default=DEFAULT_CLASSIFIER_PATH)
    p.add_argument("--extractor-path",  type=str, default=DEFAULT_EXTRACTOR_PATH)
    p.add_argument("--abstractor-path", type=str, default=DEFAULT_ABSTRACTOR_PATH)
    p.add_argument("--device",          type=str, default=None)
    p.add_argument("--load-in-4bit",    action="store_true")

    # Mode
    p.add_argument("--extractor-only", action="store_true",
                   help="Skip the abstractor (faster, for testing extractor only)")
    return p.parse_args()


def main():
    args = parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    # ── Load models ───────────────────────────────────────────────────
    print(f"Device: {device}")

    print("[1/3] Loading Classifier …")
    clf_model, clf_tok = load_classifier(args.classifier_path, device)

    print("[2/3] Loading Extractor …")
    ext_model, ext_tok = load_causal_lm(args.extractor_path, device, args.load_in_4bit)

    abs_model = abs_tok = None
    if not args.extractor_only:
        print("[3/3] Loading Abstractor …")
        abs_model, abs_tok = load_causal_lm(args.abstractor_path, device, args.load_in_4bit)
    else:
        print("[3/3] Abstractor skipped (--extractor-only)")

    print("✅ Models loaded.\n")

    # ── Prepare records ───────────────────────────────────────────────
    if args.source_text:
        # Single ad-hoc text — no GT available
        records = [{
            "source_text":       args.source_text,
            "style_key":         "?",
            "origin_style":      "?",
            "target_structure":  "?",
            "key_sentences":     "(no GT)",
            "abstractive_summary": "(no GT)",
        }]
    else:
        val = load_val(args.master_file, args.val_ratio, args.seed)
        if args.style:
            val = [r for r in val if r.get("style_key") == args.style]
            if not val:
                print(f"No val samples found for style='{args.style}'")
                return
        random.seed(args.seed)
        random.shuffle(val)
        records = val[:args.num_samples]
        print(f"Loaded {len(records)} val samples"
              + (f" (style={args.style})" if args.style else "") + "\n")

    # ── Run ───────────────────────────────────────────────────────────
    run_qualitative(
        records,
        clf_model, clf_tok,
        ext_model, ext_tok,
        abs_model, abs_tok,
        device,
        extractor_only=args.extractor_only,
    )


if __name__ == "__main__":
    main()
