"""
finetune_abstractor.py
───────────────────────
Fine-tune Qwen2.5-0.5B-Instruct as the Abstractor stage of the
Classify → Extract → Abstract pipeline.

Task: given style + structure sequence + <plan> key sentences + source text,
generate a structurally-tagged abstractive summary (<summary> block).

Data: master_data/abstractor_dataset/{train,val}.jsonl
Schema: {"messages": [system, user, assistant], "style_key": ..., ...}

Key differences from finetune_extractor.py:
  - Longer max_seq_len (source text is included in user turn)
  - sequence packing DISABLED (user turn is already long)
  - slightly lower LR (abstraction is harder than extraction)
  - DoRA (weight-decomposed LoRA) by default for better quality

Usage:
  python finetune_abstractor.py --dry-run        # CPU sanity check
  python finetune_abstractor.py                  # full training
  accelerate launch --num_processes 2 finetune_abstractor.py
  python finetune_abstractor.py --no-dora        # plain LoRA
  python finetune_abstractor.py --no-wandb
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
DATA_DIR    = os.path.join(BASE_DIR, "master_data", "abstractor_dataset")
DEFAULT_OUT = os.path.join(BASE_DIR, "checkpoints", "abstractor")

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


# ──────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="SFT Abstractor — DoRA/LoRA on Qwen2.5-0.5B")

    # Model
    p.add_argument("--model",        type=str,   default=DEFAULT_MODEL)
    p.add_argument("--dry-run",      action="store_true",
                   help="CPU sanity check: 1 step, 4 rows, no save")
    p.add_argument("--no-dora",      action="store_true",
                   help="Use plain LoRA instead of DoRA")

    # Data
    p.add_argument("--train-path",   type=str,
                   default=os.path.join(DATA_DIR, "train.jsonl"))
    p.add_argument("--val-path",     type=str,
                   default=os.path.join(DATA_DIR, "val.jsonl"))

    # Training — abstractor needs a longer context window
    p.add_argument("--epochs",       type=int,   default=3)
    p.add_argument("--lr",           type=float, default=1e-4,
                   help="Lower than extractor; abstractive generation is harder")
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--max-seq-len",  type=int,   default=1536,
                   help="Source text + plan + summary; longer than extractor")
    p.add_argument("--batch-size",   type=int,   default=1,
                   help="Keep small; user turn is long")
    p.add_argument("--grad-accum",   type=int,   default=16,
                   help="Compensates for small batch; effective batch = 16")
    p.add_argument("--logging-steps",type=int,   default=20)
    p.add_argument("--eval-steps",   type=int,   default=200)
    p.add_argument("--save-steps",   type=int,   default=200)
    p.add_argument("--output-dir",   type=str,   default=DEFAULT_OUT)
    p.add_argument("--seed",         type=int,   default=42)

    # LoRA / DoRA
    p.add_argument("--lora-r",       type=int,   default=64)
    p.add_argument("--lora-alpha",   type=int,   default=128)
    p.add_argument("--lora-dropout", type=float, default=0.05)

    # W&B
    p.add_argument("--no-wandb",        action="store_true")
    p.add_argument("--wandb-project",   type=str, default="vdt-abstractor-sft")
    p.add_argument("--wandb-run-name",  type=str, default="")

    return p.parse_args()


# ──────────────────────────────────────────────────────────────────────
# Token length analysis helper
# ──────────────────────────────────────────────────────────────────────

def log_length_stats(dataset_split, tokenizer, max_seq_len: int, name: str = "train"):
    """Print token-length percentiles to detect truncation risk."""
    lengths = [len(tokenizer.encode(ex["text"])) for ex in dataset_split.select(
        range(min(200, len(dataset_split)))
    )]
    if not lengths:
        return
    import statistics
    p50  = sorted(lengths)[len(lengths) // 2]
    p95  = sorted(lengths)[int(len(lengths) * 0.95)]
    pmax = max(lengths)
    over = sum(1 for l in lengths if l > max_seq_len)
    print(
        f"  [{name}] length — p50={p50}  p95={p95}  max={pmax}  "
        f"truncated (>{max_seq_len})={over}/{len(lengths)}"
    )


# ──────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────

def main():
    args     = parse_args()
    is_dry   = args.dry_run
    has_cuda = torch.cuda.is_available()
    is_main  = int(os.environ.get("LOCAL_RANK", 0)) == 0

    if not is_dry and not has_cuda:
        raise RuntimeError("Full training requires CUDA. Use --dry-run for CPU check.")

    adapter_type = "LoRA" if args.no_dora else "DoRA"
    print("=" * 64)
    print(f"  Abstractor SFT — {args.model}  [{adapter_type}]")
    print(f"  Mode : {'DRY-RUN (CPU, 4 rows, 1 step)' if is_dry else 'FULL'}")
    if has_cuda:
        print(f"  GPU  : {torch.cuda.device_count()} × {torch.cuda.get_device_name(0)}")
    print(f"  max_seq_len={args.max_seq_len}  (source text included in context)")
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

    # ── 3. Dataset ────────────────────────────────────────────────────
    print("\n[3/6] Loading abstractor_dataset …")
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

    def _fmt(example):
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

    if is_main and not is_dry:
        print(f"\n  Sample (first 400 chars):\n  {dataset['train'][0]['text'][:400]}…")
        log_length_stats(dataset["train"], tokenizer, args.max_seq_len, "train")
        if len(dataset["validation"]) > 0:
            log_length_stats(dataset["validation"], tokenizer, args.max_seq_len, "val")
        print()

    # ── 4. LoRA / DoRA config ─────────────────────────────────────────
    print(f"[4/6] Configuring {adapter_type} adapter …")
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules="all-linear",
        use_dora=not args.no_dora,          # DoRA by default
        task_type="CAUSAL_LM",
    )

    # ── 5. W&B ────────────────────────────────────────────────────────
    use_wandb = not args.no_wandb and not is_dry and is_main
    if use_wandb:
        try:
            import wandb
            model_tag = args.model.split("/")[-1]
            run_name  = args.wandb_run_name or f"abstractor-{model_tag}-{adapter_type.lower()}-r{args.lora_r}"
            wandb.init(
                project=args.wandb_project,
                name=run_name,
                config=vars(args),
                tags=["sft", "abstractor", adapter_type.lower(), model_tag],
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
        # Packing off: user turn already contains source text (~500-1000 tokens)
        # packing would fragment the long context and corrupt structure tags
        packing=False,
        dataset_text_field="text",
        completion_only_loss=True,           # loss on assistant turn (<summary>) only

        # Steps / epochs
        num_train_epochs=1 if is_dry else args.epochs,
        max_steps=1 if is_dry else -1,

        # Batch — abstractor needs very small batch due to long context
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
        eval_dataset=dataset["validation"] if len(dataset["validation"]) > 0 else None,
        peft_config=lora_config,
        processing_class=tokenizer,
    )

    # Recast any bf16 trainable params to fp32 (T4 doesn't support bf16 training)
    if has_cuda and not is_dry:
        recast = []
        for name, param in trainer.model.named_parameters():
            if param.requires_grad and param.dtype == torch.bfloat16:
                param.data = param.data.to(torch.float32)
                recast.append(name)
        if recast:
            print(f"  Recast {len(recast)} bf16 trainable params → fp32")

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
