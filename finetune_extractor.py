"""
finetune_extractor.py
──────────────────────
Fine-tune Qwen2.5-0.5B-Instruct (or any Qwen causal LM) as the Extractor stage
of the Classify → Extract → Abstract pipeline.

Task: given a Vietnamese source text + style hint, output the structural
sequence and 2-3 key extracted sentences (<plan> block).

Data: master_data/extractor_dataset/{train,val}.jsonl
Schema: {"messages": [system, user, assistant], "style_key": ..., ...}

Training recipe (Kaggle / consumer GPU):
  - 4-bit NF4 QLoRA  (bitsandbytes + peft)
  - completion-only loss  (assistant turn only)
  - W&B logging

Usage:
  python finetune_extractor.py --dry-run        # CPU sanity check
  python finetune_extractor.py                  # full training
  accelerate launch --num_processes 2 finetune_extractor.py
  python finetune_extractor.py --no-wandb
"""

import os
import argparse
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from peft import LoraConfig, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig

# ──────────────────────────────────────────────────────────────────────
# Defaults
# ──────────────────────────────────────────────────────────────────────

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATA_DIR    = os.path.join(BASE_DIR, "master_data", "extractor_dataset")
DEFAULT_OUT = os.path.join(BASE_DIR, "checkpoints", "extractor")

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


# ──────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="SFT Extractor — QLoRA on Qwen2.5-0.5B")

    # Model
    p.add_argument("--model",        type=str,   default=DEFAULT_MODEL,
                   help="HuggingFace model name or local path")
    p.add_argument("--dry-run",      action="store_true",
                   help="CPU sanity check: 1 step, 4 rows, no save")

    # Data
    p.add_argument("--train-path",   type=str,
                   default=os.path.join(DATA_DIR, "train.jsonl"))
    p.add_argument("--val-path",     type=str,
                   default=os.path.join(DATA_DIR, "val.jsonl"))

    # Training
    p.add_argument("--epochs",       type=int,   default=3)
    p.add_argument("--lr",           type=float, default=2e-4)
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--max-seq-len",  type=int,   default=1024)
    p.add_argument("--batch-size",   type=int,   default=2)
    p.add_argument("--grad-accum",   type=int,   default=8)
    p.add_argument("--logging-steps",type=int,   default=20)
    p.add_argument("--eval-steps",   type=int,   default=200)
    p.add_argument("--save-steps",   type=int,   default=200)
    p.add_argument("--output-dir",   type=str,   default=DEFAULT_OUT)
    p.add_argument("--seed",         type=int,   default=42)

    # LoRA
    p.add_argument("--lora-r",       type=int,   default=64)
    p.add_argument("--lora-alpha",   type=int,   default=128)
    p.add_argument("--lora-dropout", type=float, default=0.05)

    # W&B
    p.add_argument("--no-wandb",        action="store_true")
    p.add_argument("--wandb-project",   type=str, default="vdt-extractor-sft")
    p.add_argument("--wandb-run-name",  type=str, default="")

    return p.parse_args()


# ──────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────

def main():
    args      = parse_args()
    is_dry    = args.dry_run
    has_cuda  = torch.cuda.is_available()
    is_main   = int(os.environ.get("LOCAL_RANK", 0)) == 0

    if not is_dry and not has_cuda:
        raise RuntimeError("Full training requires CUDA. Use --dry-run for CPU check.")

    print("=" * 64)
    print(f"  Extractor SFT — {args.model}")
    print(f"  Mode : {'DRY-RUN (CPU, 4 rows, 1 step)' if is_dry else 'FULL'}")
    if has_cuda:
        print(f"  GPU  : {torch.cuda.device_count()} × {torch.cuda.get_device_name(0)}")
    print("=" * 64)

    # ── 1. Tokenizer ──────────────────────────────────────────────────
    print("\n[1/6] Loading tokenizer …")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # ── 2. Model ──────────────────────────────────────────────────────
    print(f"[2/6] Loading model ({args.model}) …")
    if is_dry:
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            torch_dtype=torch.float32,
            device_map="cpu",
            trust_remote_code=True,
        )
    else:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            quantization_config=bnb_config,
            device_map={"": local_rank},
            trust_remote_code=True,
            attn_implementation="eager",
        )
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=True
        )
    model.config.use_cache = False

    total_p     = sum(p.numel() for p in model.parameters())
    trainable_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parameters — total: {total_p:,}  (before LoRA adapter)")

    # ── 3. Dataset ────────────────────────────────────────────────────
    print("\n[3/6] Loading extractor_dataset …")
    for path in (args.train_path, args.val_path):
        if not os.path.isfile(path):
            print(f"  ERROR: not found → {path}")
            print("  Run split_master_dataset.py first.")
            return

    data_files = {"train": args.train_path, "validation": args.val_path}
    dataset    = load_dataset("json", data_files=data_files)

    if is_dry:
        dataset["train"]      = dataset["train"].select(range(min(4, len(dataset["train"]))))
        dataset["validation"] = dataset["validation"].select(range(min(2, len(dataset["validation"]))))

    print(f"  Train: {len(dataset['train'])}  |  Val: {len(dataset['validation'])}")

    # Apply chat template → "text" field for SFTTrainer
    def _fmt(example):
        # Drop metadata keys that SFTTrainer doesn't need
        return {"text": tokenizer.apply_chat_template(
            example["messages"],
            tokenize=False,
            add_generation_prompt=False,
        )}

    dataset = dataset.map(
        _fmt,
        remove_columns=dataset["train"].column_names,
        desc="Applying chat template",
    )

    if is_main:
        print(f"\n  Sample (first 300 chars):\n  {dataset['train'][0]['text'][:300]}…\n")

    # ── 4. LoRA config ────────────────────────────────────────────────
    print("[4/6] Configuring LoRA adapter …")
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )

    # ── 5. W&B ────────────────────────────────────────────────────────
    use_wandb = not args.no_wandb and not is_dry and is_main
    if use_wandb:
        try:
            import wandb
            run_name = args.wandb_run_name or f"extractor-{args.model.split('/')[-1]}-r{args.lora_r}"
            wandb.init(
                project=args.wandb_project,
                name=run_name,
                config=vars(args),
                tags=["sft", "extractor", "qlora", args.model.split("/")[-1]],
            )
            os.environ["WANDB_PROJECT"] = args.wandb_project
            print(f"[5/6] W&B run: {wandb.run.url}")
        except ImportError:
            print("[5/6] W&B not installed — logging disabled.")
            use_wandb = False
    else:
        print(f"[5/6] W&B: {'disabled (dry-run)' if is_dry else 'disabled (--no-wandb)'}")

    # ── 6. SFTConfig + Trainer ────────────────────────────────────────
    print("[6/6] Building SFTTrainer …")
    training_args = SFTConfig(
        output_dir=args.output_dir,
        max_length=args.max_seq_len,
        packing=False,                         # keep examples separate (plan has short outputs)
        dataset_text_field="text",
        completion_only_loss=True,             # loss on assistant turn only

        # Steps / epochs
        num_train_epochs=1 if is_dry else args.epochs,
        max_steps=1 if is_dry else -1,

        # Batch
        per_device_train_batch_size=1 if is_dry else args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=1 if is_dry else args.grad_accum,

        # Optimizer
        optim="adamw_torch" if is_dry else "paged_adamw_8bit",
        learning_rate=args.lr,
        warmup_ratio=args.warmup_ratio,
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        max_grad_norm=0.3,

        # Precision
        fp16=False if is_dry else (has_cuda and True),
        bf16=False,
        gradient_checkpointing=False if is_dry else True,
        gradient_checkpointing_kwargs=None if is_dry else {"use_reentrant": False},

        # Logging / eval / save
        logging_strategy="steps",
        logging_steps=1 if is_dry else args.logging_steps,
        eval_strategy="no" if is_dry else "steps",
        eval_steps=None if is_dry else args.eval_steps,
        save_strategy="no" if is_dry else "steps",
        save_steps=None if is_dry else args.save_steps,
        save_total_limit=3,
        load_best_model_at_end=False if is_dry else True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,

        # Misc
        seed=args.seed,
        report_to="none" if (is_dry or not use_wandb) else "wandb",
        dataloader_num_workers=0 if is_dry else 2,
        dataloader_pin_memory=not is_dry,
        remove_unused_columns=True,
        ddp_find_unused_parameters=False,
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        peft_config=lora_config,
        processing_class=tokenizer,
    )

    trainable_p = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    total_p     = sum(p.numel() for p in trainer.model.parameters())
    print(f"  Trainable: {trainable_p:,} / {total_p:,}  ({100 * trainable_p / total_p:.2f}%)\n")

    # ── Train ─────────────────────────────────────────────────────────
    print("Starting training …\n")
    result = trainer.train()

    if is_dry:
        print(f"\n{'=' * 64}")
        print(f"  DRY-RUN COMPLETE")
        print(f"  Loss after 1 step: {result.metrics.get('train_loss', 'N/A')}")
        print(f"  Pipeline verified — OK.")
        print(f"{'=' * 64}")
        return

    # ── Save ──────────────────────────────────────────────────────────
    adapter_dir = os.path.join(args.output_dir, "final_adapter")
    trainer.save_model(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    print(f"\n✅  Adapter saved → {adapter_dir}")
    print(f"   Final metrics: {result.metrics}")

    if use_wandb and is_main:
        import wandb
        wandb.log({"final/" + k: v for k, v in result.metrics.items()})
        wandb.finish()


if __name__ == "__main__":
    main()
