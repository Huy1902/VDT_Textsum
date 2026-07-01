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

BASE_DIR            = os.path.dirname(os.path.abspath(__file__))
MASTER_DATA_DIR     = os.path.join(BASE_DIR, "master_data")
EXTRACTOR_VAL_JSONL = os.path.join(MASTER_DATA_DIR, "extractor_dataset", "val.jsonl")
ABSTRACTOR_VAL_JSONL= os.path.join(MASTER_DATA_DIR, "abstractor_dataset", "val.jsonl")

# Must match split_master_dataset.py
STYLE_LABEL_MAP: dict[str, int] = {
    "báo_chí":    0,
    "chính_luận": 1,
    "khoa_học":   2,
    "hành_chính": 3,
    "sinh_hoạt":  4,
}

# Vietnamese style label → style_key normalisation (display → key)
_VIET_STYLE_TO_KEY = {
    "Báo chí":    "báo_chí",
    "Chính luận": "chính_luận",
    "Khoa học":   "khoa_học",
    "Hành chính": "hành_chính",
    "Sinh hoạt":  "sinh_hoạt",
}

# Inverse: label_id → style_key (built from inference_pipeline.py's map)
_ID_TO_STYLE_KEY = _LABEL_TO_STYLE_KEY   # {0: "báo_chí", …}


# ──────────────────────────────────────────────────────────────────────────────
# Data loading — pre-split val sets (no overlap with train)
# ──────────────────────────────────────────────────────────────────────────────

def _read_jsonl(path: str) -> list[dict]:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _parse_extractor_record(rec: dict) -> dict:
    """Extract source_text, style_key, and key_sentences from an extractor messages record."""
    user_content = next(m["content"] for m in rec["messages"] if m["role"] == "user")
    assistant_content = next(m["content"] for m in rec["messages"] if m["role"] == "assistant")

    # Parse style from first line: "[Văn phong: Khoa học]"
    style_viet = ""
    m = re.search(r"\[Văn phong:\s*(.+?)\]", user_content)
    if m:
        style_viet = m.group(1).strip()
    style_key = _VIET_STYLE_TO_KEY.get(style_viet, style_viet.lower().replace(" ", "_"))

    # Parse source_text: everything after "Văn bản gốc:\n"
    src_match = re.search(r"Văn bản gốc:\n(.+)", user_content, re.DOTALL)
    source_text = src_match.group(1).strip() if src_match else user_content

    # key_sentences: the full assistant output (includes structure tag + <plan>)
    key_sentences = assistant_content.strip()

    return {"source_text": source_text, "style_key": style_key, "key_sentences": key_sentences}


def _parse_abstractor_record(rec: dict) -> str:
    """Return the abstractive_summary (assistant content) from an abstractor messages record."""
    content = next(m["content"] for m in rec["messages"] if m["role"] == "assistant")
    return content.strip()


def load_val_from_datasets(
    extractor_val: str = EXTRACTOR_VAL_JSONL,
    abstractor_val: str = ABSTRACTOR_VAL_JSONL,
) -> list[dict]:
    """Load the pre-split val sets that were produced by split_master_dataset.py.

    These files are guaranteed to contain NO overlap with the corresponding
    train.jsonl files, so there is zero data-leakage risk.
    The extractor and abstractor val files are aligned row-by-row (same records,
    same order), so we zip them to recover all four GT fields.
    """
    ext_recs = _read_jsonl(extractor_val)
    abs_recs = _read_jsonl(abstractor_val)

    if len(ext_recs) != len(abs_recs):
        warnings.warn(
            f"Record count mismatch: extractor val has {len(ext_recs)}, "
            f"abstractor val has {len(abs_recs)}. Using min."
        )

    records = []
    for ext, abs_ in zip(ext_recs, abs_recs):
        row = _parse_extractor_record(ext)
        row["abstractive_summary"] = _parse_abstractor_record(abs_)
        records.append(row)
    return records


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


def try_ter(preds: list[str], refs: list[str]) -> Optional[float]:
    try:
        import evaluate
        ter = evaluate.load("ter")
        res = ter.compute(predictions=preds, references=refs)
        return res["score"]
    except Exception as e:
        warnings.warn(f"TER skipped: {e}")
        return None


def try_meteor(preds: list[str], refs: list[str]) -> Optional[float]:
    try:
        import evaluate
        meteor = evaluate.load("meteor")
        res = meteor.compute(predictions=preds, references=refs)
        return res["meteor"] * 100
    except Exception as e:
        warnings.warn(f"METEOR skipped: {e}")
        return None


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="End-to-end evaluation of Classify → Extract → Abstract pipeline"
    )
    p.add_argument("--extractor-val",   type=str, default=EXTRACTOR_VAL_JSONL,
                   help="Pre-split extractor val.jsonl (no train overlap)")
    p.add_argument("--abstractor-val",  type=str, default=ABSTRACTOR_VAL_JSONL,
                   help="Pre-split abstractor val.jsonl (no train overlap)")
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
    p.add_argument("--wandb-project",    type=str, default="vdt-textsum-sft",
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

    # ── Load pre-split val sets (zero train-overlap) ───────────────────
    print(f"Loading val sets:")
    print(f"  Extractor : {args.extractor_val}")
    print(f"  Abstractor: {args.abstractor_val}")
    val = load_val_from_datasets(
        extractor_val  = args.extractor_val,
        abstractor_val = args.abstractor_val,
    )
    print(f"  Loaded     : {len(val)} records")

    if args.num_samples > 0:
        val = val[:args.num_samples]
        print(f"  Capped at  : {len(val)}")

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
    ter     = try_ter(pred_summaries, gt_summaries)
    meteor  = try_meteor(pred_summaries, gt_summaries)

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
    if meteor is not None: print(f"    METEOR    : {meteor:.2f}")
    if bscore is not None: print(f"    BERTScore : {bscore:.2f}")
    if ter    is not None: print(f"    TER       : {ter:.2f}")
    print(SEP)

    # ── Save outputs ──────────────────────────────────────────────────
    metrics = {
        "num_samples":         n,
        "classifier_accuracy": clf_acc,
        "extractor_rouge1":    ext_avg["rouge1"],
        "extractor_rouge2":    ext_avg["rouge2"],
        "extractor_rougeL":    ext_avg["rougeL"],
        "rouge1":   abs_avg["rouge1"],
        "rouge2":   abs_avg["rouge2"],
        "rougeL":   abs_avg["rougeL"],
    }
    if bleu   is not None: metrics["bleu"]      = bleu
    if chrf   is not None: metrics["chrf"]      = chrf
    if meteor is not None: metrics["meteor"]    = meteor
    if bscore is not None: metrics["bertscore_f1"] = bscore
    if ter    is not None: metrics["ter"] = ter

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
