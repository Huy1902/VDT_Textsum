"""
QLoRA SFT for controllable Vietnamese text summarization.

Fine-tunes Qwen3 on Kaggle T4×2 GPUs using:
  - 4-bit NF4 quantization   (bitsandbytes / QLoRA)
  - LoRA adapters             (peft, use_dora=False)
  - SFTTrainer                (trl)
  - Completion-only loss      (masks system+user tokens)
  - Sequence packing          (BFD strategy)

Counterpart: sft_dora.py uses DoRA + NEFTune instead.
Run both and compare via W&B.

References
----------
  QLoRA : Dettmers et al., "QLoRA: Efficient Finetuning of Quantized LLMs" (NeurIPS 2023)
  LoRA  : Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models" (ICLR 2022)
  SFT   : Ouyang et al., "Training language models to follow instructions" (NeurIPS 2022)

Usage
-----
  # CPU dry-run (verifies shapes + syntax locally)
  python sft_qlora.py --model-size 0.6b --dry-run

  # Full Kaggle training on T4×2
  accelerate launch --num_processes 2 sft_qlora.py --model-size 4b
"""

import os
import argparse
import json
import torch

from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from peft import LoraConfig, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig


# ──────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────

MODEL_MAP = {
    "0.6b": "Qwen/Qwen3-0.6B-Base",
    "4b":   "Qwen/Qwen3-4B-Base",
}

SFT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sft_style_data")


# ──────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="QLoRA SFT for Vietnamese Summarization"
    )

    # Model
    p.add_argument("--model-size", choices=["0.6b", "4b"], default="4b",
                   help="Qwen3 variant to fine-tune")
    p.add_argument("--dry-run", action="store_true",
                   help="CPU dry-run: no quant, 5 rows, 1 step")

    # Training
    p.add_argument("--num-train-epochs", type=int, default=3)
    p.add_argument("--learning-rate", type=float, default=2e-4)
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--max-seq-length", type=int, default=1024)
    p.add_argument("--per-device-train-batch-size", type=int, default=1)
    p.add_argument("--gradient-accumulation-steps", type=int, default=8)
    p.add_argument("--logging-steps", type=int, default=10)
    p.add_argument("--save-steps", type=int, default=250)
    p.add_argument("--eval-steps", type=int, default=250)
    p.add_argument("--output-dir", type=str,
                   default="./checkpoints/qwen3-sft-qlora")
    p.add_argument("--seed", type=int, default=42)

    # W&B
    p.add_argument("--wandb-project", type=str, default="vdt-textsum-sft")
    p.add_argument("--wandb-run-name", type=str, default=None)

    return p.parse_args()


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def build_formatting_func(tokenizer):
    """Return a map function that applies the chat template to each example."""

    def _fmt(example):
        text = tokenizer.apply_chat_template(
            example["messages"],
            tokenize=False,
            add_generation_prompt=False,
        )
        return {"text": text}

    return _fmt


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────

def main():
    args = parse_args()
    model_name = MODEL_MAP[args.model_size]
    is_dry_run = args.dry_run
    has_cuda = torch.cuda.is_available()
    is_main = int(os.environ.get("LOCAL_RANK", 0)) == 0

    if not is_dry_run and not has_cuda:
        raise RuntimeError(
            "Full training requires CUDA GPU. Use --dry-run for CPU validation."
        )

    print("=" * 60)
    print(f"  QLoRA SFT — {model_name}")
    print(f"  Mode: {'DRY-RUN (CPU, 5 rows, 1 step)' if is_dry_run else 'FULL (Kaggle T4)'}")
    if has_cuda:
        n_gpu = torch.cuda.device_count()
        print(f"  GPU:  {n_gpu} × {torch.cuda.get_device_name(0)}")
    print("=" * 60)

    # ── 1. Tokenizer ──────────────────────────
    tokenizer = AutoTokenizer.from_pretrained(
        model_name, trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # ── 2. Model ──────────────────────────────
    if is_dry_run:
        # CPU, full precision, no quantization
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=torch.float32,
            device_map="cpu",
            trust_remote_code=True,
        )
    else:
        # 4-bit NF4 quantization (QLoRA)
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map={"": local_rank},
            dtype=torch.float32,
            trust_remote_code=True,
            attn_implementation="eager",
        )
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=True
        )

    model.config.use_cache = False

    # ── 3. Dataset ────────────────────────────
    if is_dry_run:
        dataset = load_dataset(
            "json",
            data_files={"train": os.path.join(SFT_DIR, "sft_test.jsonl")},
        )
        dataset["train"] = dataset["train"].select(range(5))
        print(f"\n  Dry-run dataset: {len(dataset['train'])} rows from sft_test.jsonl")
    else:
        dataset = load_dataset("json", data_files={
            "train": os.path.join(SFT_DIR, "sft_train.jsonl"),
            "test":  os.path.join(SFT_DIR, "sft_test.jsonl"),
        })
        print(f"\n  Train: {len(dataset['train'])} rows")
        print(f"  Test:  {len(dataset['test'])} rows")

    fmt_fn = build_formatting_func(tokenizer)
    dataset = dataset.map(
        fmt_fn,
        remove_columns=dataset["train"].column_names,
        desc="Applying chat template",
    )

    print(f"\n  Sample (first 300 chars):\n  {dataset['train'][0]['text'][:300]}...\n")

    # ── 4. LoRA adapter config (vanilla LoRA) ─
    # Standard LoRA without weight decomposition. Targets the same
    # projection layers as DoRA for a fair comparison.
    lora_config = LoraConfig(
        r=64,
        lora_alpha=128,
        lora_dropout=0.05,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        use_dora=False,
        bias="none",
        task_type="CAUSAL_LM",
    )

    # ── 5. SFT training arguments ────────────
    # completion_only_loss=True masks system + user tokens so only
    # assistant-response tokens contribute to the cross-entropy loss.
    training_args = SFTConfig(
        output_dir=args.output_dir,
        max_length=args.max_seq_length,
        packing=True,
        dataset_text_field="text",
        completion_only_loss=True,

        # Steps / epochs
        num_train_epochs=1 if is_dry_run else args.num_train_epochs,
        max_steps=1 if is_dry_run else -1,

        # Batch
        per_device_train_batch_size=(
            1 if is_dry_run else args.per_device_train_batch_size
        ),
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=(
            1 if is_dry_run else args.gradient_accumulation_steps
        ),

        # Optimizer
        optim="adamw_torch" if is_dry_run else "paged_adamw_8bit",
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        max_grad_norm=0.3,

        # Precision
        fp16=False if is_dry_run else True,
        bf16=False,
        gradient_checkpointing=False if is_dry_run else True,
        gradient_checkpointing_kwargs=(
            None if is_dry_run else {"use_reentrant": False}
        ),

        # Logging / eval / save
        logging_strategy="steps",
        logging_steps=1 if is_dry_run else args.logging_steps,
        eval_strategy="no" if is_dry_run else "steps",
        eval_steps=None if is_dry_run else args.eval_steps,
        save_strategy="no" if is_dry_run else "steps",
        save_steps=None if is_dry_run else args.save_steps,
        save_total_limit=3,
        load_best_model_at_end=False if is_dry_run else True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,

        # Misc
        seed=args.seed,
        report_to="none" if is_dry_run else "wandb",
        dataloader_num_workers=0 if is_dry_run else 2,
        dataloader_pin_memory=not is_dry_run,
        remove_unused_columns=True,
        ddp_find_unused_parameters=False,
    )

    # ── 6. W&B init (full mode only) ─────────
    if not is_dry_run and is_main:
        import wandb
        model_short = model_name.split("/")[-1]
        run_name = args.wandb_run_name or f"sft-qlora-{model_short}"
        wandb.init(
            project=args.wandb_project,
            name=run_name,
            config=vars(args),
            tags=["sft", "qlora", model_short],
        )
        os.environ["WANDB_PROJECT"] = args.wandb_project

    # ── 7. Trainer ────────────────────────────
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset.get("test"),
        peft_config=lora_config,
        processing_class=tokenizer,
    )

    # Guard: recast any bf16 trainable params to fp32 for fp16 GradScaler.
    # Some bitsandbytes builds re-cast adapter weights to bf16 during
    # optimizer state init; this prevents GradScaler from seeing bf16.
    if has_cuda and not is_dry_run:
        recast = []
        for name, param in trainer.model.named_parameters():
            if param.requires_grad and param.dtype == torch.bfloat16:
                param.data = param.data.to(torch.float32)
                recast.append(name)
        if recast:
            print(f"  Recast {len(recast)} bf16 params → fp32")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"\n  Trainable: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)\n")

    # ── 8. Train ──────────────────────────────
    print("Starting training...\n")
    result = trainer.train()

    if is_dry_run:
        loss = result.metrics.get("train_loss", "N/A")
        print(f"\n{'=' * 60}")
        print(f"  DRY-RUN COMPLETE")
        print(f"  Loss after 1 step: {loss}")
        print(f"  Pipeline verified — shapes and syntax OK.")
        print(f"{'=' * 60}")
    else:
        # Save final adapter + tokenizer
        adapter_dir = os.path.join(args.output_dir, "final_adapter")
        trainer.save_model(adapter_dir)
        tokenizer.save_pretrained(adapter_dir)
        print(f"\n  Adapter saved to {adapter_dir}")
        print(f"  Final metrics: {result.metrics}")

        # Save metrics JSON
        metrics_path = os.path.join(args.output_dir, "train_metrics.json")
        with open(metrics_path, "w") as f:
            json.dump(result.metrics, f, indent=2)
        print(f"  Metrics saved to {metrics_path}")

        if is_main:
            import wandb
            wandb.log({"final/" + k: v for k, v in result.metrics.items()})
            wandb.finish()


if __name__ == "__main__":
    main()