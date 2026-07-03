"""
evaluate_benchmarks.py
──────────────────────
Evaluate the Classify → Extract → Abstract pipeline on **official**
Vietnamese summarization benchmark datasets for standardised comparison
against published SOTA results (ViT5, BARTpho, mBART, mT5).

Supported benchmarks:
  1. VietNews  — single-doc abstractive (22,644 test samples, word-segmented)
  2. WikiLingua — single-doc abstractive (3,902 test samples, raw Vietnamese)

Metrics: ROUGE-1/2/L, BLEU, chrF, METEOR, BERTScore, TER

Usage:
  # VietNews (random 2000 samples)
  python evaluate_benchmarks.py --benchmark vietnews --num-samples 2000

  # WikiLingua (all 3902 samples)
  python evaluate_benchmarks.py --benchmark wikilingua

  # Both benchmarks, custom adapter
  python evaluate_benchmarks.py --benchmark all \\
      --abstractor-path grpo_adapter \\
      --num-samples 1000

  # Quick smoke test
  python evaluate_benchmarks.py --benchmark vietnews --num-samples 10

Kaggle / Colab:
  Datasets are auto-downloaded from their original sources if not found locally:
    - VietNews : git clone https://github.com/ThanhChinhBK/vietnews.git
    - WikiLingua: HuggingFace datasets  GEM/wiki_lingua (Vietnamese split)
"""

import os
import re
import json
import glob
import argparse
import random
import subprocess
import warnings
import time
from collections import defaultdict
from typing import Optional

import torch
from rouge_score import rouge_scorer as rouge_lib

from inference_pipeline import (
    SummarizationPipeline,
    DEFAULT_CLASSIFIER_PATH,
    DEFAULT_EXTRACTOR_PATH,
    DEFAULT_ABSTRACTOR_PATH,
)

# ──────────────────────────────────────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────────────────────────────────────

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

VIETNEWS_TEST_DIR  = os.path.join(BASE_DIR, "dataset", "vietnews-master", "data", "test_tokenized")
WIKILINGUA_TEST    = os.path.join(BASE_DIR, "dataset", "wikilingua", "test.json")

# Original dataset sources (for auto-download on Kaggle / Colab)
VIETNEWS_GIT_URL   = "https://github.com/ThanhChinhBK/vietnews.git"
WIKILINGUA_HF_REPO = "GEM/wiki_lingua"

# ──────────────────────────────────────────────────────────────────────────────
# Auto-download helpers (for Kaggle / Colab where datasets aren't in the repo)
# ──────────────────────────────────────────────────────────────────────────────

def ensure_vietnews(test_dir: str = VIETNEWS_TEST_DIR) -> str:
    """Download VietNews from GitHub if the test split is not found locally.

    On Kaggle/Colab the `dataset/` folder is gitignored, so we clone the
    original repo from https://github.com/ThanhChinhBK/vietnews.git

    Returns the path to the test_tokenized directory.
    """
    if os.path.isdir(test_dir) and glob.glob(os.path.join(test_dir, "*.txt.seg")):
        return test_dir  # already present

    dataset_dir = os.path.join(BASE_DIR, "dataset")
    clone_target = os.path.join(dataset_dir, "vietnews-master")

    print(f"\n📥  VietNews not found locally. Cloning from GitHub …")
    print(f"    {VIETNEWS_GIT_URL}")
    os.makedirs(dataset_dir, exist_ok=True)

    subprocess.run(
        ["git", "clone", "--depth", "1", VIETNEWS_GIT_URL, clone_target],
        check=True,
    )

    resolved = os.path.join(clone_target, "data", "test_tokenized")
    if not os.path.isdir(resolved):
        raise FileNotFoundError(
            f"Cloned VietNews but test_tokenized not found at {resolved}. "
            f"Check the repo structure."
        )
    print(f"    ✅ VietNews cloned → {resolved}")
    return resolved


def ensure_wikilingua(test_path: str = WIKILINGUA_TEST) -> str:
    """Download WikiLingua Vietnamese from HuggingFace if not found locally.

    Uses the `datasets` library to pull the Vietnamese split from
    GEM/wiki_lingua and saves it as the expected JSON-lines format.

    Returns the path to the test.json file.
    """
    if os.path.isfile(test_path):
        return test_path  # already present

    print(f"\n📥  WikiLingua not found locally. Downloading from HuggingFace …")
    print(f"    {WIKILINGUA_HF_REPO}  (Vietnamese split)")

    try:
        from datasets import load_dataset as hf_load
    except ImportError:
        raise ImportError(
            "The `datasets` library is required to download WikiLingua. "
            "Install it with: pip install datasets"
        )

    ds = hf_load(WIKILINGUA_HF_REPO, name="vi", trust_remote_code=True)

    wikilingua_dir = os.path.dirname(test_path)
    os.makedirs(wikilingua_dir, exist_ok=True)

    # Save each split as JSON-lines in our expected format: {"src": [...], "tgt": [...]}
    for split_name, hf_split_name in [("train", "train"), ("val", "validation"), ("test", "test")]:
        if hf_split_name not in ds:
            continue
        out_path = os.path.join(wikilingua_dir, f"{split_name}.json")
        print(f"    Writing {split_name} → {out_path} ({len(ds[hf_split_name])} samples)")
        with open(out_path, "w", encoding="utf-8") as f:
            for row in ds[hf_split_name]:
                # GEM/wiki_lingua stores source/target as structured objects;
                # extract the Vietnamese text fields
                src_text = row.get("source", "") or ""
                tgt_text = row.get("target", "") or ""
                # If the HF dataset gives plain strings, wrap as sentence lists
                src_sents = src_text.split(" . ") if isinstance(src_text, str) else src_text
                tgt_sents = tgt_text.split(" . ") if isinstance(tgt_text, str) else tgt_text
                f.write(json.dumps({"src": src_sents, "tgt": tgt_sents}, ensure_ascii=False) + "\n")

    if not os.path.isfile(test_path):
        raise FileNotFoundError(
            f"Downloaded WikiLingua but test.json not found at {test_path}. "
            f"Check the HuggingFace dataset structure."
        )
    print(f"    ✅ WikiLingua saved → {wikilingua_dir}/")
    return test_path


# ──────────────────────────────────────────────────────────────────────────────
# Data Loaders
# ──────────────────────────────────────────────────────────────────────────────

def desegment(text: str) -> str:
    """Remove VietNews word-segmentation underscores.

    VietNews uses compound word segmentation (e.g., 'xã_hội' → 'xã hội',
    'tìm_kiếm' → 'tìm kiếm'). We convert to raw Vietnamese for our pipeline.
    """
    return text.replace("_", " ")


def load_vietnews_test(test_dir: str = VIETNEWS_TEST_DIR, seed: int = 42,
                       num_samples: int = -1) -> list[dict]:
    """Load VietNews test split.  Auto-downloads if not found locally.

    File format (each .txt.seg):
        Line 0: Title
        Line 1: (blank)
        Line 2: Summary / Abstract  ← reference
        Line 3: (blank)
        Line 4+: Body content       ← source
    """
    test_dir = ensure_vietnews(test_dir)
    files = sorted(glob.glob(os.path.join(test_dir, "*.txt.seg")))
    if not files:
        raise FileNotFoundError(f"No .txt.seg files found in {test_dir}")

    print(f"  Found {len(files)} VietNews test files")

    # Shuffle deterministically for reproducible subsampling
    rng = random.Random(seed)
    indices = list(range(len(files)))
    rng.shuffle(indices)

    if num_samples > 0:
        indices = indices[:num_samples]

    records = []
    skipped = 0
    for idx in indices:
        fpath = files[idx]
        with open(fpath, "r", encoding="utf-8") as f:
            lines = f.read().strip().split("\n")

        if len(lines) < 5:
            skipped += 1
            continue

        # title = lines[0]
        reference_summary = lines[2].strip()  # word-segmented
        body_lines = [l.strip() for l in lines[4:] if l.strip()]
        source_text = " ".join(body_lines)     # word-segmented

        # De-segment for pipeline input
        source_raw = desegment(source_text)
        reference_raw = desegment(reference_summary)

        if not source_raw or not reference_raw:
            skipped += 1
            continue

        records.append({
            "source_text": source_raw,
            "reference": reference_raw,
            "reference_segmented": reference_summary,  # keep for optional segmented ROUGE
            "file": os.path.basename(fpath),
        })

    if skipped:
        print(f"  Skipped {skipped} malformed files")
    print(f"  Loaded {len(records)} VietNews test samples")
    return records


def load_wikilingua_test(test_path: str = WIKILINGUA_TEST,
                         seed: int = 42,
                         num_samples: int = -1) -> list[dict]:
    """Load WikiLingua Vietnamese test split.  Auto-downloads if not found locally.

    File format (JSON lines):
        {"src": ["sentence1", "sentence2", ...], "tgt": ["summary_sent1", ...]}
    """
    test_path = ensure_wikilingua(test_path)
    records = []
    with open(test_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            # Handle both list-of-sentences and plain-string formats
            src = obj.get("src", obj.get("source", ""))
            tgt = obj.get("tgt", obj.get("target", ""))
            src_text = " ".join(src) if isinstance(src, list) else src
            tgt_text = " ".join(tgt) if isinstance(tgt, list) else tgt

            if not src_text.strip() or not tgt_text.strip():
                continue

            records.append({
                "source_text": src_text,
                "reference": tgt_text,
            })

    print(f"  Loaded {len(records)} WikiLingua test samples")

    if num_samples > 0:
        rng = random.Random(seed)
        rng.shuffle(records)
        records = records[:num_samples]
        print(f"  Subsampled to {len(records)} samples")

    return records


# ──────────────────────────────────────────────────────────────────────────────
# Metric helpers (reused from evaluate_pipeline.py)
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
# SOTA baselines for comparison display
# ──────────────────────────────────────────────────────────────────────────────

SOTA_BASELINES = {
    "vietnews": {
        "ViT5-Large":  {"rouge1": 63.37, "rouge2": 34.24, "rougeL": 43.55},
        "ViT5-Base":   {"rouge1": 62.77, "rouge2": 33.16, "rougeL": 42.75},
        "BARTpho":     {"rouge1": 61.14, "rouge2": 30.31, "rougeL": 40.15},
        "mBART":       {"rouge1": 59.81, "rouge2": 28.28, "rougeL": 38.71},
        "mT5":         {"rouge1": 58.05, "rouge2": 26.76, "rougeL": 37.38},
    },
    "wikilingua": {
        "ViT5-Large":  {"rouge1": 41.50, "rouge2": 18.20, "rougeL": 33.80},
        "ViT5-Base":   {"rouge1": 39.70, "rouge2": 16.40, "rougeL": 32.10},
        "BARTpho":     {"rouge1": 38.20, "rouge2": 15.10, "rougeL": 30.50},
    },
}


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Evaluate pipeline on official Vietnamese summarization benchmarks"
    )
    p.add_argument("--benchmark", type=str, default="all",
                   choices=["vietnews", "wikilingua", "all"],
                   help="Which benchmark(s) to evaluate on")
    p.add_argument("--num-samples", type=int, default=-1,
                   help="Max samples per benchmark (-1 = all)")
    p.add_argument("--seed", type=int, default=42)

    # Model paths
    p.add_argument("--classifier-path", type=str, default=DEFAULT_CLASSIFIER_PATH)
    p.add_argument("--extractor-path",  type=str, default=DEFAULT_EXTRACTOR_PATH)
    p.add_argument("--abstractor-path", type=str, default=DEFAULT_ABSTRACTOR_PATH)

    p.add_argument("--device",       type=str, default=None)
    p.add_argument("--load-in-4bit", action="store_true")
    p.add_argument("--naturalize",   action="store_true", default=True,
                   help="Strip [Label]: markers for natural output (default: True)")

    # Output
    p.add_argument("--output-dir", type=str,
                   default=os.path.join(BASE_DIR, "eval_results", "benchmarks"),
                   help="Directory for benchmark results")

    # W&B
    p.add_argument("--wandb-project", type=str, default="vdt-textsum-sft")
    p.add_argument("--no-wandb",      action="store_true", help="Disable W&B logging")

    return p.parse_args()


# ──────────────────────────────────────────────────────────────────────────────
# Single-benchmark evaluator
# ──────────────────────────────────────────────────────────────────────────────

def evaluate_benchmark(
    benchmark_name: str,
    records: list[dict],
    pipeline: SummarizationPipeline,
    output_dir: str,
) -> dict:
    """Run the pipeline on a list of records and compute metrics."""

    print(f"\n{'='*60}")
    print(f"  EVALUATING: {benchmark_name.upper()}")
    print(f"  Samples: {len(records)}")
    print(f"{'='*60}\n")

    per_sample = []
    all_rouge = []
    start_time = time.time()

    for i, rec in enumerate(records):
        source_text = rec["source_text"]
        reference   = rec["reference"]

        if i % 50 == 0 or i == len(records) - 1:
            elapsed = time.time() - start_time
            rate = (i + 1) / elapsed if elapsed > 0 else 0
            eta = (len(records) - i - 1) / rate if rate > 0 else 0
            print(f"  [{i+1:5d}/{len(records)}]  rate={rate:.2f} samples/s  ETA={eta/60:.1f}min", flush=True)

        result = pipeline(source_text, verbose=False)
        pred_summary = result["summary"]

        # Compute ROUGE
        r = rouge_scores(pred_summary, reference)
        all_rouge.append(r)

        per_sample.append({
            "source_text":    source_text[:500],  # truncate for storage
            "reference":      reference,
            "pred_summary":   pred_summary,
            "pred_style":     result.get("style_label", ""),
            "pred_structure": result.get("structure", ""),
            "rouge1":         r["rouge1"],
            "rouge2":         r["rouge2"],
            "rougeL":         r["rougeL"],
            **{k: v for k, v in rec.items() if k not in ("source_text", "reference")},
        })

    total_time = time.time() - start_time

    # ── Aggregate ROUGE ───────────────────────────────────────────────
    avg_rouge = mean_dict(all_rouge)

    # ── Heavy metrics on full set ─────────────────────────────────────
    pred_summaries = [s["pred_summary"] for s in per_sample]
    gt_summaries   = [s["reference"]    for s in per_sample]

    bleu    = try_bleu(pred_summaries, gt_summaries)
    chrf    = try_chrf(pred_summaries, gt_summaries)
    bscore  = try_bertscore(pred_summaries, gt_summaries)
    ter     = try_ter(pred_summaries, gt_summaries)
    meteor  = try_meteor(pred_summaries, gt_summaries)

    # ── Build metrics dict ────────────────────────────────────────────
    metrics = {
        "benchmark":    benchmark_name,
        "num_samples":  len(per_sample),
        "total_time_s": round(total_time, 1),
        "rouge1":       round(avg_rouge["rouge1"], 2),
        "rouge2":       round(avg_rouge["rouge2"], 2),
        "rougeL":       round(avg_rouge["rougeL"], 2),
    }
    if bleu   is not None: metrics["bleu"]         = round(bleu, 2)
    if chrf   is not None: metrics["chrf"]         = round(chrf, 2)
    if meteor is not None: metrics["meteor"]       = round(meteor, 2)
    if bscore is not None: metrics["bertscore_f1"] = round(bscore, 2)
    if ter    is not None: metrics["ter"]          = round(ter, 2)

    # ── Print comparison table ────────────────────────────────────────
    SEP = "=" * 70
    print(f"\n{SEP}")
    print(f"  {benchmark_name.upper()} — BENCHMARK RESULTS")
    print(SEP)
    print(f"  Samples : {len(per_sample)}")
    print(f"  Time    : {total_time:.0f}s ({total_time/len(per_sample):.2f}s/sample)")
    print()

    # Comparison table header
    print(f"  {'Model':<25s} {'R-1':>7s} {'R-2':>7s} {'R-L':>7s}")
    print(f"  {'─'*25} {'─'*7} {'─'*7} {'─'*7}")

    # SOTA baselines
    baselines = SOTA_BASELINES.get(benchmark_name, {})
    for name, scores in baselines.items():
        print(f"  {name:<25s} {scores['rouge1']:7.2f} {scores['rouge2']:7.2f} {scores['rougeL']:7.2f}")

    # Our results (highlighted)
    print(f"  {'─'*25} {'─'*7} {'─'*7} {'─'*7}")
    print(f"  {'★ Ours (Pipeline)':<25s} {metrics['rouge1']:7.2f} {metrics['rouge2']:7.2f} {metrics['rougeL']:7.2f}")
    print()

    # Additional metrics
    if bleu   is not None: print(f"  BLEU      : {bleu:.2f}")
    if chrf   is not None: print(f"  chrF      : {chrf:.2f}")
    if meteor is not None: print(f"  METEOR    : {meteor:.2f}")
    if bscore is not None: print(f"  BERTScore : {bscore:.2f}")
    if ter    is not None: print(f"  TER       : {ter:.2f}")
    print(SEP)

    # ── Save results ──────────────────────────────────────────────────
    bench_dir = os.path.join(output_dir, benchmark_name)
    os.makedirs(bench_dir, exist_ok=True)

    metrics_path = os.path.join(bench_dir, "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"\n  ✅ Metrics → {metrics_path}")

    samples_path = os.path.join(bench_dir, "predictions.jsonl")
    with open(samples_path, "w", encoding="utf-8") as f:
        for s in per_sample:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"  ✅ Predictions → {samples_path}")

    return metrics


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    random.seed(args.seed)

    # ── Determine which benchmarks to run ─────────────────────────────
    benchmarks_to_run = []
    if args.benchmark in ("vietnews", "all"):
        benchmarks_to_run.append("vietnews")
    if args.benchmark in ("wikilingua", "all"):
        benchmarks_to_run.append("wikilingua")

    print(f"\n{'='*60}")
    print(f"  OFFICIAL BENCHMARK EVALUATION")
    print(f"  Benchmarks : {', '.join(benchmarks_to_run)}")
    print(f"  Samples    : {args.num_samples if args.num_samples > 0 else 'all'} per benchmark")
    print(f"  Naturalize : {args.naturalize}")
    print(f"  Output dir : {args.output_dir}")
    print(f"{'='*60}\n")

    # ── Load pipeline ─────────────────────────────────────────────────
    pipeline = SummarizationPipeline(
        classifier_path = args.classifier_path,
        extractor_path  = args.extractor_path,
        abstractor_path = args.abstractor_path,
        device          = args.device,
        load_in_4bit    = args.load_in_4bit,
        naturalize      = args.naturalize,
    )

    # ── W&B init ──────────────────────────────────────────────────────
    if not args.no_wandb:
        try:
            import wandb
            adapter_name = os.path.basename(args.abstractor_path.rstrip("/"))
            wandb.init(
                project=args.wandb_project,
                name=f"bench-{'-'.join(benchmarks_to_run)}-{adapter_name}",
                config=vars(args),
                tags=["eval", "benchmark"] + benchmarks_to_run,
            )
        except Exception as e:
            warnings.warn(f"W&B init failed: {e}")
            args.no_wandb = True

    # ── Run benchmarks ────────────────────────────────────────────────
    all_results = {}

    for bench_name in benchmarks_to_run:
        print(f"\n📂 Loading {bench_name} test data …")

        if bench_name == "vietnews":
            records = load_vietnews_test(
                seed=args.seed, num_samples=args.num_samples
            )
        elif bench_name == "wikilingua":
            records = load_wikilingua_test(
                seed=args.seed, num_samples=args.num_samples
            )
        else:
            raise ValueError(f"Unknown benchmark: {bench_name}")

        metrics = evaluate_benchmark(
            benchmark_name=bench_name,
            records=records,
            pipeline=pipeline,
            output_dir=args.output_dir,
        )
        all_results[bench_name] = metrics

        # Log to W&B
        if not args.no_wandb:
            try:
                import wandb
                wandb.log({f"{bench_name}/{k}": v for k, v in metrics.items()
                           if isinstance(v, (int, float))})
            except Exception:
                pass

    # ── Final summary ─────────────────────────────────────────────────
    print(f"\n\n{'='*70}")
    print("  FINAL SUMMARY — ALL BENCHMARKS")
    print(f"{'='*70}")
    print(f"\n  {'Benchmark':<15s} {'N':>6s} {'R-1':>7s} {'R-2':>7s} {'R-L':>7s} {'Time':>8s}")
    print(f"  {'─'*15} {'─'*6} {'─'*7} {'─'*7} {'─'*7} {'─'*8}")
    for name, m in all_results.items():
        print(f"  {name:<15s} {m['num_samples']:6d} {m['rouge1']:7.2f} {m['rouge2']:7.2f} "
              f"{m['rougeL']:7.2f} {m['total_time_s']:7.0f}s")
    print(f"{'='*70}")

    # Save combined summary
    summary_path = os.path.join(args.output_dir, "benchmark_summary.json")
    os.makedirs(args.output_dir, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"\n✅ Combined summary → {summary_path}")

    # ── W&B finish ────────────────────────────────────────────────────
    if not args.no_wandb:
        try:
            import wandb
            wandb.summary.update({
                f"{name}/{k}": v
                for name, m in all_results.items()
                for k, v in m.items()
                if isinstance(v, (int, float))
            })
            wandb.finish()
            print("✅ W&B run finished.")
        except Exception:
            pass


if __name__ == "__main__":
    main()
