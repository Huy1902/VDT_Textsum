"""
Baseline Evaluation — Pre-finetune Performance
================================================
Evaluates the base model (no LoRA adapter) on val/test splits and logs
ROUGE + perplexity metrics to W&B. Run this BEFORE SFT training to
establish a baseline to compare against.

Usage
-----
  # Evaluate Qwen3-0.6B-base on val set
  python evaluate.py --model_name Qwen/Qwen3-0.6B-base

  # Evaluate Qwen3-4B-base on test set with more samples
  python evaluate.py \
      --model_name Qwen/Qwen3-4B-base \
      --split sft_test \
      --num_samples 200

  # Evaluate a finetuned adapter
  python evaluate.py \
      --model_name Qwen/Qwen3-4B-base \
      --adapter_path ./checkpoints/qwen3-sft-dora/final_adapter \
      --wandb_run_name eval-sft-epoch3
"""

import os
import argparse
import json
import math
import torch
import wandb
import numpy as np
from tqdm import tqdm
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

# ROUGE for summarization quality
from rouge_score import rouge_scorer




def parse_args():
    p = argparse.ArgumentParser(description="Evaluate summarization model (baseline or finetuned)")

    # Model
    p.add_argument("--model_name", type=str, default="Qwen/Qwen3-4B-base",
                    help="HuggingFace base model ID")
    p.add_argument("--adapter_path", type=str, default=None,
                    help="Path to LoRA adapter. If None, evaluates the raw base model.")

    # Data
    p.add_argument("--data_dir", type=str, default="sft_style_data",
                    help="Directory containing sft_train.jsonl, sft_test.jsonl")
    p.add_argument("--data", type=str, default="sft_style_data/sft_test_natural.jsonl",
                    help="test path")                    
    p.add_argument("--split", type=str, default="sft_test", choices=["sft_train", "sft_test"],
                    help="Which split to evaluate on")
    p.add_argument("--num_samples", type=int, default=100,
                    help="Number of samples to evaluate. Use -1 for all.")

    # Generation
    p.add_argument("--max_new_tokens", type=int, default=256,
                    help="Max tokens to generate for summaries")
    p.add_argument("--max_input_length", type=int, default=1280,
                    help="Max tokens for the input prompt (truncation)")

    # Quantization
    p.add_argument("--use_4bit", action="store_true", default=True)
    p.add_argument("--no-use_4bit", dest="use_4bit", action="store_false")

    # W&B
    p.add_argument("--wandb_project", type=str, default="vdt-textsum-sft",
                    help="W&B project (same project as SFT for comparison)")
    p.add_argument("--wandb_run_name", type=str, default=None)

    # Misc
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch_size", type=int, default=1,
                    help="Batch size for perplexity computation")

    return p.parse_args()


def load_model_and_tokenizer(args):
    """Load base model (optionally with LoRA adapter). Auto-detects CPU/GPU."""
    HAS_CUDA = torch.cuda.is_available()

    if not HAS_CUDA:
        print("⚠ No CUDA GPU detected — running on CPU (pipeline check mode)")
        args.use_4bit = False  # bitsandbytes requires CUDA

    bnb_config = None
    if args.use_4bit and HAS_CUDA:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            # Use fp16 compute dtype — T4 has 65 TFLOPS fp16 vs 8.1 TFLOPS fp32.
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )

    tokenizer = AutoTokenizer.from_pretrained(
        args.adapter_path or args.model_name,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  # left-pad for generation

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        quantization_config=bnb_config,
        device_map="auto" if HAS_CUDA else "cpu",
        torch_dtype=torch.float32 if HAS_CUDA else torch.float32,
        trust_remote_code=True,
        attn_implementation="eager",
    )

    if args.adapter_path:
        print(f"Loading LoRA adapter from {args.adapter_path}")
        model = PeftModel.from_pretrained(model, args.adapter_path)

    model.eval()
    return model, tokenizer


def compute_perplexity(model, tokenizer, examples, max_length=1536, batch_size=1):
    """Compute perplexity on the full (input + target) sequences.

    This measures how well the model predicts the target tokens given the input,
    which is a good proxy for language modeling quality.
    """
    total_loss = 0.0
    total_tokens = 0

    for i in tqdm(range(0, len(examples), batch_size), desc="Computing perplexity"):
        batch = examples[i : i + batch_size]

        texts = []
        for ex in batch:
            messages = ex["messages"]
            text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            )
            texts.append(text)

        encodings = tokenizer(
            texts,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
            padding=True,
        ).to(model.device)

        with torch.no_grad():
            outputs = model(**encodings, labels=encodings["input_ids"])
            # outputs.loss is the mean cross-entropy per token
            num_tokens = (encodings["attention_mask"]).sum().item()
            total_loss += outputs.loss.item() * num_tokens
            total_tokens += num_tokens

    avg_loss = total_loss / total_tokens
    perplexity = math.exp(avg_loss)
    return perplexity, avg_loss


def generate_summaries(model, tokenizer, examples, max_new_tokens=256, max_input_length=1280):
    """Generate summaries for a list of examples."""
    predictions = []

    for ex in tqdm(examples, desc="Generating summaries"):
        messages = [m for m in ex["messages"] if m["role"] != "assistant"]
        inputs = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        # Truncate if too long
        input_ids = inputs["input_ids"][:, :max_input_length].to(model.device)
        attention_mask = inputs["attention_mask"][:, :max_input_length].to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=1.0,
                repetition_penalty=1.1,
            )

        generated_ids = outputs[0][input_ids.shape[-1]:]
        prediction = tokenizer.decode(generated_ids, skip_special_tokens=True)
        predictions.append(prediction)
        print("prediction", prediction)

    return predictions


def compute_all_metrics(predictions, references):
    """Compute ROUGE and 5 popular metrics: BLEU, CHRF, METEOR, BERTScore, and TER."""
    results = {}
    print("Computing metrics...")

    # 1. ROUGE
    from rouge_score import rouge_scorer
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    total_r1, total_r2, total_rl = 0.0, 0.0, 0.0
    for ref, pred in zip(references, predictions):
        scores = scorer.score(ref, pred)
        total_r1 += scores['rouge1'].fmeasure
        total_r2 += scores['rouge2'].fmeasure
        total_rl += scores['rougeL'].fmeasure
    
    n = len(predictions)
    results["rouge1"] = (total_r1 / n) * 100 if n > 0 else 0
    results["rouge2"] = (total_r2 / n) * 100 if n > 0 else 0
    results["rougeL"] = (total_rl / n) * 100 if n > 0 else 0

    try:
        import evaluate
        # 2. BLEU
        print("Computing BLEU...")
        bleu = evaluate.load("bleu")
        bleu_res = bleu.compute(predictions=predictions, references=references)
        results["bleu"] = bleu_res["bleu"] * 100

        # 3. CHRF
        print("Computing CHRF...")
        chrf = evaluate.load("chrf")
        chrf_res = chrf.compute(predictions=predictions, references=references)
        results["chrf"] = chrf_res["score"]

        # 4. METEOR
        print("Computing METEOR...")
        meteor = evaluate.load("meteor")
        meteor_res = meteor.compute(predictions=predictions, references=references)
        results["meteor"] = meteor_res["meteor"] * 100

        # 5. BERTScore
        print("Computing BERTScore...")
        bertscore = evaluate.load("bertscore")
        bs_res = bertscore.compute(predictions=predictions, references=references, lang="vi")
        results["bertscore_f1"] = (sum(bs_res["f1"]) / len(bs_res["f1"])) * 100
        
        # 6. TER (Translation Edit Rate)
        print("Computing TER...")
        ter = evaluate.load("ter")
        ter_res = ter.compute(predictions=predictions, references=references)
        results["ter"] = ter_res["score"]

    except Exception as e:
        print(f"Warning: Could not compute all additional metrics: {e}")
        print("Please ensure `evaluate`, `bert_score`, `sacrebleu`, and `nltk` are installed.")

    print("\n--- Final Metrics ---")
    for k, v in results.items():
        print(f"{k.upper()}: {v:.2f}")

    return results


def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    # ── Determine run type ────────────────────
    model_short = args.model_name.split("/")[-1]
    if args.adapter_path:
        run_type = "finetuned"
        adapter_name = os.path.basename(args.adapter_path.rstrip("/"))
        default_run_name = f"eval-{model_short}-{adapter_name}"
    else:
        run_type = "baseline"
        default_run_name = f"eval-baseline-{model_short}"

    run_name = args.wandb_run_name or default_run_name

    # ── Initialize W&B ────────────────────────
    wandb.init(
        project=args.wandb_project,
        name=run_name,
        config=vars(args),
        tags=["eval", run_type, model_short],
    )

    print(f"\n{'='*60}")
    print(f"  Evaluation — {run_type.upper()}")
    print(f"  Model: {args.model_name}")
    if args.adapter_path:
        print(f"  Adapter: {args.adapter_path}")
    print(f"  Split: {args.split}  |  Samples: {args.num_samples}")
    print(f"  W&B: {args.wandb_project} / {run_name}")
    print(f"{'='*60}\n")

    # ── Load model ────────────────────────────
    model, tokenizer = load_model_and_tokenizer(args)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model loaded. Total params: {total_params:,}")

    # ── Load data ─────────────────────────────
    split_file = os.path.join(args.data_dir, f"{args.split}.jsonl")
    dataset = load_dataset("json", data_files=args.data, split="train")  # HF loads single file as "train"
    print(f"Loaded {len(dataset)} examples from {split_file}")

    # if args.num_samples > 0:
    #     dataset = dataset.shuffle(seed=args.seed).select(range(min(args.num_samples, len(dataset))))
    examples = list(dataset)
    print(f"Evaluating on {len(examples)} samples\n")

    # ── 1. Perplexity ─────────────────────────
    print("📊 Computing perplexity...")
    perplexity, avg_loss = compute_perplexity(
        model, tokenizer, examples, batch_size=args.batch_size
    )
    print(f"  Perplexity: {perplexity:.2f}")
    print(f"  Avg Loss:   {avg_loss:.4f}\n")

    # ── 2. Generation + ROUGE ─────────────────
    print("📝 Generating summaries...")
    predictions = generate_summaries(
        model, tokenizer, examples,
        max_new_tokens=args.max_new_tokens,
        max_input_length=args.max_input_length,
    )
    references = [
        next(m["content"] for m in ex["messages"] if m["role"] == "assistant")
        for ex in examples
    ]

    computed_metrics = compute_all_metrics(predictions, references)

    # ── 3. Log to W&B ─────────────────────────
    metrics = {
        "perplexity": perplexity,
        "avg_loss": avg_loss,
        "num_samples": len(examples),
        "split": args.split,
        "run_type": run_type,
    }
    metrics.update(computed_metrics)
    wandb.log(metrics)
    wandb.summary.update(metrics)

    # ── Qualitative Generation (~10 samples) ──
    print("\n" + "─"*60)
    print("🔍 QUALITATIVE GENERATION (10 SAMPLES)")
    print("─"*60)
    for i in range(min(10, len(examples))):
        source = next((m["content"] for m in examples[i]["messages"] if m["role"] == "user"), "")
        print(f"\n[Sample {i+1}]")
        print(f"Source (first 100): {source[:100]}...")
        print(f"Reference:          {references[i]}")
        print(f"Prediction:         {predictions[i]}")
    print("─"*60 + "\n")

    # Log a W&B table with sample predictions
    table = wandb.Table(columns=["source (first 300)", "reference", "prediction"])
    for i, (ref, pred) in enumerate(zip(references[:20], predictions[:20])):
        src = next((m["content"] for m in examples[i]["messages"] if m["role"] == "user"), "")
        table.add_data(src[:300], ref, pred)
    wandb.log({"predictions": table})

    # ── 4. Save locally ───────────────────────
    results_dir = os.path.join("eval_results", run_name)
    os.makedirs(results_dir, exist_ok=True)

    metrics_path = os.path.join(results_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    predictions_path = os.path.join(results_dir, "predictions.jsonl")
    with open(predictions_path, "w", encoding="utf-8") as f:
        for ex, pred, ref in zip(examples, predictions, references):
            src = next((m["content"] for m in ex["messages"] if m["role"] == "user"), "")
            json.dump({
                "source_text": src,
                "reference": ref,
                "prediction": pred,
            }, f, ensure_ascii=False)
            f.write("\n")

    print(f"💾 Results saved to {results_dir}/")
    print(f"📝 Metrics: {metrics_path}")
    print(f"📝 Predictions: {predictions_path}")

    wandb.finish()
    print("\n✅ Evaluation complete!")


if __name__ == "__main__":
    main()
