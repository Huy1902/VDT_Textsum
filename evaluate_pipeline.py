"""
evaluate_pipeline.py
─────────────────────
Evaluate the full Classify → Extract → Abstract pipeline against
held-out records from master_data/master_dataset.jsonl.

Val split is produced on-the-fly with the same stratified 10% logic
as split_master_dataset.py — no pre-split files needed.

Metrics computed:
  Classifier : accuracy, macro-F1 (vs ground-truth style_key)
  Extractor  : ROUGE-1/2/L  (generated plan vs ground-truth key_sentences)
  Abstractor : ROUGE-1/2/L, BLEU, chrF, BERTScore  (vs abstractive_summary)
  Pipeline   : end-to-end ROUGE on final summary

Usage:
  python evaluate_pipeline.py                        # full val set
  python evaluate_pipeline.py --num-samples 50       # quick smoke-test
  python evaluate_pipeline.py --load-in-4bit         # T4 / 16 GB GPU
  python evaluate_pipeline.py --output-file eval_results/pipeline_eval.jsonl
"""

import os
import re
import json
import random
import argparse
import warnings
from collections import defaultdict
from typing import Optional

import wandb

import torch
from rouge_score import rouge_scorer as rouge_lib

from inference_pipeline import (
    SummarizationPipeline,
    DEFAULT_CLASSIFIER_PATH,
    DEFAULT_EXTRACTOR_PATH,
    DEFAULT_ABSTRACTOR_PATH,
    LABEL_MAP,
    _LABEL_TO_STYLE_KEY,
)

# ──────────────────────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────────────────────

BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
MASTER_JSONL  = os.path.join(BASE_DIR, "master_data", "master_dataset.jsonl")

# Must match split_master_dataset.py
STYLE_LABEL_MAP: dict[str, int] = {
    "báo_chí":    0,
    "chính_luận": 1,
    "khoa_học":   2,
    "hành_chính": 3,
    "sinh_hoạt":  4,
}

# Inverse: label_id → style_key (built from inference_pipeline.py's map)
_ID_TO_STYLE_KEY = _LABEL_TO_STYLE_KEY   # {0: "báo_chí", …}


# ──────────────────────────────────────────────────────────────────────────────
# Data loading & stratified val split
# ──────────────────────────────────────────────────────────────────────────────

def load_master(path: str) -> list[dict]:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def stratified_val_split(
    records: list[dict],
    val_ratio: float = 0.10,
    seed: int = 42,
) -> list[dict]:
    """Return the val subset using the same stratified logic as split_master_dataset.py."""
    rng = random.Random(seed)
    buckets: dict[str, list] = defaultdict(list)
    for rec in records:
        buckets[rec.get("style_key", "unknown")].append(rec)

    val = []
    for items in buckets.values():
        rng.shuffle(items)
        n_val = max(1, round(len(items) * val_ratio)) if len(items) >= 2 else 0
        val.extend(items[:n_val])

    rng.shuffle(val)
    return val


# ──────────────────────────────────────────────────────────────────────────────
# Metric helpers
# ──────────────────────────────────────────────────────────────────────────────

_rouge = rouge_lib.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False)


def rouge_scores(pred: str, ref: str) -> dict[str, float]:
    s = _rouge.score(ref, pred)
    return {
        "rouge1": s["rouge1"].fmeasure * 100,
        "rouge2": s["rouge2"].fmeasure * 100,
        "rougeL": s["rougeL"].fmeasure * 100,
    }


def mean_dict(dicts: list[dict]) -> dict[str, float]:
    if not dicts:
        return {}
    keys = dicts[0].keys()
    return {k: sum(d[k] for d in dicts) / len(dicts) for k in keys}


def try_bertscore(preds: list[str], refs: list[str]) -> Optional[float]:
    try:
        import evaluate
        bs = evaluate.load("bertscore")
        res = bs.compute(predictions=preds, references=refs, lang="vi")
        return sum(res["f1"]) / len(res["f1"]) * 100
    except Exception as e:
        warnings.warn(f"BERTScore skipped: {e}")
        return None


def try_bleu(preds: list[str], refs: list[str]) -> Optional[float]:
    try:
        import evaluate
        bleu = evaluate.load("bleu")
        res = bleu.compute(predictions=preds, references=refs)
        return res["bleu"] * 100
    except Exception as e:
        warnings.warn(f"BLEU skipped: {e}")
        return None


def try_chrf(preds: list[str], refs: list[str]) -> Optional[float]:
    try:
        import evaluate
        chrf = evaluate.load("chrf")
        res = chrf.compute(predictions=preds, references=refs)
        return res["score"]
    except Exception as e:
        warnings.warn(f"chrF skipped: {e}")
        return None


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="End-to-end evaluation of Classify → Extract → Abstract pipeline"
    )
    p.add_argument("--master-file",      type=str, default=MASTER_JSONL)
    p.add_argument("--val-ratio",        type=float, default=0.10,
                   help="Val fraction (default: 0.10, same as split_master_dataset.py)")
    p.add_argument("--num-samples",      type=int, default=-1,
                   help="Max val samples to evaluate (-1 = all)")
    p.add_argument("--seed",             type=int, default=42)

    # Model paths
    p.add_argument("--classifier-path",  type=str, default=DEFAULT_CLASSIFIER_PATH)
    p.add_argument("--extractor-path",   type=str, default=DEFAULT_EXTRACTOR_PATH)
    p.add_argument("--abstractor-path",  type=str, default=DEFAULT_ABSTRACTOR_PATH)

    p.add_argument("--device",           type=str, default=None)
    p.add_argument("--load-in-4bit",     action="store_true")

    p.add_argument("--output-file",      type=str, default=None,
                   help="Save per-sample results to JSONL")
    p.add_argument("--metrics-file",     type=str,
                   default=os.path.join(BASE_DIR, "eval_results", "pipeline_metrics.json"),
                   help="Save aggregate metrics to JSON")

    # W&B
    p.add_argument("--wandb-project",    type=str, default="vdt-textsum-pipeline",
                   help="W&B project name")
    p.add_argument("--wandb-run-name",   type=str, default=None,
                   help="W&B run name (auto-generated if not set)")
    p.add_argument("--no-wandb",         action="store_true",
                   help="Disable W&B logging")

    return p.parse_args()


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    # ── W&B init ───────────────────────────────────────────────────────
    run_name = args.wandb_run_name or "eval-pipeline"
    if not args.no_wandb:
        wandb.init(
            project=args.wandb_project,
            name=run_name,
            config=vars(args),
            tags=["eval", "pipeline", "classify-extract-abstract"],
        )

    # ── Load master dataset & build val split ──────────────────────────
    print(f"Loading master dataset: {args.master_file}")
    master = load_master(args.master_file)
    print(f"  Total records: {len(master)}")

    val = stratified_val_split(master, val_ratio=args.val_ratio, seed=args.seed)
    print(f"  Val records  : {len(val)}  (val_ratio={args.val_ratio})")

    # Filter records that have all required GT fields
    val = [
        r for r in val
        if r.get("source_text") and r.get("key_sentences") and r.get("abstractive_summary")
    ]
    print(f"  After filter : {len(val)}  (all GT fields present)")

    if args.num_samples > 0:
        val = val[:args.num_samples]
        print(f"  Capped at    : {len(val)}")

    if not val:
        print("ERROR: No valid val records found.")
        if not args.no_wandb:
            wandb.finish()
        return

    # ── Load pipeline ──────────────────────────────────────────────────
    pipeline = SummarizationPipeline(
        classifier_path = args.classifier_path,
        extractor_path  = args.extractor_path,
        abstractor_path = args.abstractor_path,
        device          = args.device,
        load_in_4bit    = args.load_in_4bit,
    )

    # ── Per-sample evaluation ──────────────────────────────────────────
    per_sample  = []
    clf_correct = 0
    ext_rouge   = []
    abs_rouge   = []

    print(f"\nEvaluating {len(val)} samples …\n")
    for i, rec in enumerate(val):
        source_text   = rec["source_text"]
        gt_style_key  = rec.get("style_key", "")
        gt_plan       = rec["key_sentences"]
        gt_summary    = rec["abstractive_summary"]
        gt_label_id   = STYLE_LABEL_MAP.get(gt_style_key, -1)

        print(f"  [{i+1:3d}/{len(val)}] style={gt_style_key}", end=" ", flush=True)

        result = pipeline(source_text, verbose=False)

        # ── Classifier accuracy ────────────────────────────────────────
        pred_style_key = result["style_key"]
        clf_hit = int(pred_style_key == gt_style_key)
        clf_correct += clf_hit

        # ── Extractor ROUGE ───────────────────────────────────────────
        ext_r = rouge_scores(result["plan"], gt_plan)
        ext_rouge.append(ext_r)

        # ── Abstractor ROUGE ──────────────────────────────────────────
        abs_r = rouge_scores(result["summary"], gt_summary)
        abs_rouge.append(abs_r)

        print(
            f"| clf={'✓' if clf_hit else '✗'}  "
            f"ext_R1={ext_r['rouge1']:.1f}  "
            f"abs_R1={abs_r['rouge1']:.1f}"
        )

        per_sample.append({
            "source_text":      source_text,
            "gt_style_key":     gt_style_key,
            "pred_style_key":   pred_style_key,
            "clf_correct":      clf_hit,
            "gt_plan":          gt_plan,
            "pred_plan":        result["plan"],
            "gt_summary":       gt_summary,
            "pred_summary":     result["summary"],
            "ext_rouge1":       ext_r["rouge1"],
            "ext_rouge2":       ext_r["rouge2"],
            "ext_rougeL":       ext_r["rougeL"],
            "abs_rouge1":       abs_r["rouge1"],
            "abs_rouge2":       abs_r["rouge2"],
            "abs_rougeL":       abs_r["rougeL"],
        })

    # ── Aggregate metrics ──────────────────────────────────────────────
    n = len(per_sample)
    clf_acc = clf_correct / n * 100

    ext_avg = mean_dict(ext_rouge)
    abs_avg = mean_dict(abs_rouge)

    # Optional heavy metrics on abstractions
    pred_summaries = [s["pred_summary"] for s in per_sample]
    gt_summaries   = [s["gt_summary"]   for s in per_sample]

    bleu    = try_bleu(pred_summaries, gt_summaries)
    chrf    = try_chrf(pred_summaries, gt_summaries)
    bscore  = try_bertscore(pred_summaries, gt_summaries)

    # Per-style classifier accuracy
    style_correct: dict[str, int] = defaultdict(int)
    style_total:   dict[str, int] = defaultdict(int)
    for s in per_sample:
        style_total[s["gt_style_key"]] += 1
        style_correct[s["gt_style_key"]] += s["clf_correct"]

    # ── Print report ──────────────────────────────────────────────────
    SEP = "=" * 60
    print(f"\n{SEP}")
    print("  PIPELINE EVALUATION RESULTS")
    print(SEP)
    print(f"  Samples evaluated : {n}")
    print(f"\n  [CLASSIFIER]")
    print(f"    Accuracy  : {clf_acc:.2f}%")
    print(f"    Per style :")
    for sk in sorted(style_total):
        acc = style_correct[sk] / style_total[sk] * 100
        print(f"      {sk:<16s}: {acc:.1f}%  ({style_correct[sk]}/{style_total[sk]})")
    print(f"\n  [EXTRACTOR]  (pred plan vs gt key_sentences)")
    print(f"    ROUGE-1   : {ext_avg['rouge1']:.2f}")
    print(f"    ROUGE-2   : {ext_avg['rouge2']:.2f}")
    print(f"    ROUGE-L   : {ext_avg['rougeL']:.2f}")
    print(f"\n  [ABSTRACTOR] (pred summary vs gt abstractive_summary)")
    print(f"    ROUGE-1   : {abs_avg['rouge1']:.2f}")
    print(f"    ROUGE-2   : {abs_avg['rouge2']:.2f}")
    print(f"    ROUGE-L   : {abs_avg['rougeL']:.2f}")
    if bleu   is not None: print(f"    BLEU      : {bleu:.2f}")
    if chrf   is not None: print(f"    chrF      : {chrf:.2f}")
    if bscore is not None: print(f"    BERTScore : {bscore:.2f}")
    print(SEP)

    # ── Save outputs ──────────────────────────────────────────────────
    metrics = {
        "num_samples":         n,
        "val_ratio":           args.val_ratio,
        "classifier_accuracy": clf_acc,
        "extractor_rouge1":    ext_avg["rouge1"],
        "extractor_rouge2":    ext_avg["rouge2"],
        "extractor_rougeL":    ext_avg["rougeL"],
        "abstractor_rouge1":   abs_avg["rouge1"],
        "abstractor_rouge2":   abs_avg["rouge2"],
        "abstractor_rougeL":   abs_avg["rougeL"],
    }
    if bleu   is not None: metrics["abstractor_bleu"]      = bleu
    if chrf   is not None: metrics["abstractor_chrf"]      = chrf
    if bscore is not None: metrics["abstractor_bertscore"] = bscore

    # Per-style classifier accuracy as flat metrics for W&B
    style_acc_metrics = {
        f"clf_acc/{sk}": style_correct[sk] / style_total[sk] * 100
        for sk in style_total
    }

    os.makedirs(os.path.dirname(args.metrics_file), exist_ok=True)
    with open(args.metrics_file, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"\n✅  Metrics saved → {args.metrics_file}")

    if args.output_file:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_file)), exist_ok=True)
        with open(args.output_file, "w", encoding="utf-8") as f:
            for s in per_sample:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
        print(f"✅  Per-sample results → {args.output_file}")

    # ── W&B logging ───────────────────────────────────────────────────
    if not args.no_wandb:
        # Log aggregate metrics
        wandb_metrics = {**metrics, **style_acc_metrics}
        wandb.log(wandb_metrics)
        wandb.summary.update(wandb_metrics)

        # Qualitative predictions table (up to 20 samples)
        table = wandb.Table(
            columns=[
                "source (first 300)",
                "gt_style", "pred_style", "clf_correct",
                "gt_plan (first 200)",   "pred_plan (first 200)",
                "gt_summary",            "pred_summary",
                "ext_rouge1", "abs_rouge1",
            ]
        )
        for s in per_sample[:20]:
            table.add_data(
                s["source_text"][:300],
                s["gt_style_key"],
                s["pred_style_key"],
                "✓" if s["clf_correct"] else "✗",
                s["gt_plan"][:200],
                s["pred_plan"][:200],
                s["gt_summary"],
                s["pred_summary"],
                round(s["ext_rouge1"], 2),
                round(s["abs_rouge1"], 2),
            )
        wandb.log({"pipeline_predictions": table})

        wandb.finish()
        print("✅  W&B run finished.")


if __name__ == "__main__":
    main()
