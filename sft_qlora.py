"""
QLoRA SFT for Vietnamese Text Summarization
=============================================
Fine-tunes Qwen3-0.6B (or Qwen3-4B) on T4×2 GPUs using:
  • 4-bit NF4 quantization  (bitsandbytes)
  • LoRA adapters            (peft)
  • SFTTrainer               (trl)
  • DeepSpeed ZeRO-2 or Accelerate FSDP for multi-GPU

Usage
-----
  # 1. Single-GPU quick test
  python sft_qlora.py

  # 2. Multi-GPU (recommended for T4×2)
  accelerate launch --num_processes 2 sft_qlora.py

  # 3. Override model / hyperparams via CLI
  accelerate launch --num_processes 2 sft_qlora.py \
      --model_name Qwen/Qwen3-4B \
      --max_seq_length 2048 \
      --num_train_epochs 3 \
      --per_device_train_batch_size 2 \
      --gradient_accumulation_steps 8

Data format (JSONL)
-------------------
Each line: {"source_text": "...", "target_text": "..."}
Produced by `load_standardize_datasets.py`.
"""

import os
import argparse
import json
import torch
import wandb
from datasets import load_dataset, DatasetDict
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig


# ──────────────────────────────────────────────
# CLI Arguments
# ──────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="QLoRA SFT for Vietnamese Summarization")

    # Model
    p.add_argument("--model_name", type=str, default="Qwen/Qwen3-4B-base",
                    help="HuggingFace model ID (e.g. Qwen/Qwen3-0.6B-base or Qwen/Qwen3-4B-base)")

    # Data
    p.add_argument("--data_dir", type=str, default="data_splits",
                    help="Directory containing train.jsonl, val.jsonl, test.jsonl")
    p.add_argument("--test_samples", type=int, default=0,
                    help="If > 0, subset the datasets to this many samples for fast pipeline testing.")
    p.add_argument("--max_length", type=int, default=1536,
                    help="Maximum sequence length (input + output). 1536 fits T4 16GB well.")

    # QLoRA
    p.add_argument("--lora_r", type=int, default=64,
                    help="LoRA rank")
    p.add_argument("--lora_alpha", type=int, default=128,
                    help="LoRA alpha (scaling = alpha / r)")
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--use_4bit", action="store_true", default=True,
                    help="Enable 4-bit NF4 quantization (QLoRA). Disable with --no-use_4bit.")
    p.add_argument("--no-use_4bit", dest="use_4bit", action="store_false")

    # Training
    p.add_argument("--output_dir", type=str, default="./checkpoints/qwen3-sft-qlora")
    p.add_argument("--num_train_epochs", type=int, default=3)
    p.add_argument("--per_device_train_batch_size", type=int, default=4,
                    help="Per-device batch size. 4 works well on T4 16GB with 1536 ctx.")
    p.add_argument("--per_device_eval_batch_size", type=int, default=4)
    p.add_argument("--gradient_accumulation_steps", type=int, default=4,
                    help="Effective batch = per_device * accum * num_gpus = 4*4*2 = 32")
    p.add_argument("--learning_rate", type=float, default=2e-4)
    p.add_argument("--warmup_ratio", type=float, default=0.05)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--lr_scheduler_type", type=str, default="cosine")
    p.add_argument("--logging_steps", type=int, default=25)
    p.add_argument("--eval_steps", type=int, default=250)
    p.add_argument("--save_steps", type=int, default=500)
    p.add_argument("--save_total_limit", type=int, default=3)
    p.add_argument("--bf16", action="store_true", default=False,
                    help="Use bf16 mixed precision (not supported on T4, use fp16 instead)")
    p.add_argument("--fp16", action="store_true", default=True,
                    help="Use fp16 mixed precision (recommended for T4)")
    p.add_argument("--no-fp16", dest="fp16", action="store_false")
    p.add_argument("--gradient_checkpointing", action="store_true", default=True,
                    help="Reduce VRAM by recomputing activations (slight speed trade-off)")
    p.add_argument("--seed", type=int, default=42)

    # W&B
    p.add_argument("--wandb_project", type=str, default="vdt-textsum-sft",
                    help="Weights & Biases project name")
    p.add_argument("--wandb_run_name", type=str, default=None,
                    help="W&B run name. Auto-generated if not set.")

    return p.parse_args()


# ──────────────────────────────────────────────
# System / User prompt template
# ──────────────────────────────────────────────
SYSTEM_PROMPT = (
    "Bạn là một trợ lý AI chuyên tóm tắt văn bản tiếng Việt. "
    "Hãy đọc văn bản nguồn và viết một bản tóm tắt ngắn gọn, chính xác và trung thực."
)


def format_chat(example, tokenizer):
    """Convert a single example into the chat-template string.

    Returns a dict with a single key "text" containing the fully formatted
    conversation (including the assistant's response) so that SFTTrainer can
    tokenize it directly.
    """
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": example["source_text"]},
        {"role": "assistant", "content": example["target_text"]},
    ]
    # apply_chat_template with tokenize=False returns the raw string
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )
    return {"text": text}


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────
def main():
    args = parse_args()

    # ── Device detection ──────────────────────
    HAS_CUDA = torch.cuda.is_available()
    if not HAS_CUDA:
        print("⚠ No CUDA GPU detected — running on CPU (pipeline check mode)")
        args.use_4bit = False
        args.fp16 = False
        args.bf16 = False
        args.gradient_checkpointing = False

    if HAS_CUDA and "LOCAL_RANK" not in os.environ and torch.cuda.device_count() > 1:
        # Restrict to GPU 0 only when not launched via accelerate.
        # Prevents Trainer's DataParallel from scattering inputs to GPU:1
        # while 4-bit model weights live on GPU:0 → illegal memory access.
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
        print("⚠ Multi-GPU detected without accelerate. Restricting to GPU 0 to prevent DataParallel crash.")

    # T4 does NOT support bf16 — force fp16
    if HAS_CUDA and args.bf16 and not torch.cuda.is_bf16_supported():
        print("⚠ bf16 not supported on this GPU, falling back to fp16")
        args.bf16 = False
        args.fp16 = True

    # ── 0. Initialize W&B ─────────────────────
    model_short = args.model_name.split("/")[-1]
    run_name = args.wandb_run_name or f"sft-{model_short}-r{args.lora_r}-lr{args.learning_rate}"
    wandb.init(
        project=args.wandb_project,
        name=run_name,
        config=vars(args),
        tags=["sft", "qlora", model_short],
    )
    os.environ["WANDB_PROJECT"] = args.wandb_project  # for HF Trainer integration

    device_name = torch.cuda.get_device_name(0) if HAS_CUDA else "CPU"
    num_devices = torch.cuda.device_count() if HAS_CUDA else 1

    print(f"{'='*60}")
    print(f"  QLoRA SFT — {args.model_name}")
    print(f"  Device: {num_devices} × {device_name}")
    print(f"  4-bit: {args.use_4bit}  |  LoRA r={args.lora_r}  α={args.lora_alpha}")
    print(f"  Max seq length: {args.max_length}")
    print(f"  Effective batch: {args.per_device_train_batch_size} × {args.gradient_accumulation_steps} × {num_devices}")
    print(f"  W&B: {args.wandb_project} / {run_name}")
    print(f"{'='*60}\n")

    # ── 1. Load tokenizer ────────────────────
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"  # required for SFT training

    # ── 2. Load dataset ──────────────────────
    data_files = {
        "train": os.path.join(args.data_dir, "train.jsonl"),
        "validation": os.path.join(args.data_dir, "val.jsonl"),
        "test": os.path.join(args.data_dir, "test.jsonl"),
    }
    dataset = load_dataset("json", data_files=data_files)

    # ── 2b. Subset for testing if requested ──────────
    if args.test_samples > 0:
        print(f"\n[TEST MODE] Subsetting datasets to {args.test_samples} samples...")
        for split in dataset.keys():
            n = min(args.test_samples, len(dataset[split]))
            dataset[split] = dataset[split].select(range(n))

    print(f"Dataset loaded: {dataset}")

    # Format into chat template strings
    dataset = dataset.map(
        lambda ex: format_chat(ex, tokenizer),
        remove_columns=dataset["train"].column_names,
        desc="Formatting chat templates",
    )
    print(f"Sample formatted text (first 500 chars):\n{dataset['train'][0]['text'][:500]}\n")

    # ── 3. Quantization config ───────────────
    bnb_config = None
    if args.use_4bit:
        # bnb_4bit_compute_dtype must match the AMP dtype used for training (fp16/bf16).
        # A mismatch here causes the GradScaler to crash with dtype mismatch errors.
        compute_dtype = torch.bfloat16 if args.bf16 else torch.float16
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,  # nested quantization saves ~0.4 bits/param
        )

    # ── 4. Load model ────────────────────────
    if HAS_CUDA:
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        device_map = {"": local_rank}
    else:
        device_map = "cpu"

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        quantization_config=bnb_config,
        device_map=device_map,
        torch_dtype=torch.float16 if HAS_CUDA else torch.float32,  # FIX 2: use torch_dtype, not dtype
        trust_remote_code=True,
        attn_implementation="eager",  # "flash_attention_2" if Ampere+, T4 uses eager
    )

    # FIX 3: Always set is_model_parallel=True on multi-GPU to prevent HF Trainer from
    # wrapping a 4-bit PEFT model in DataParallel, which crashes (device mismatch +
    # bitsandbytes does not support DataParallel replication).
    # This must be set unconditionally whenever device_count > 1, not just when
    # LOCAL_RANK is absent — the original guard was too narrow.
    if HAS_CUDA and torch.cuda.device_count() > 1:
        model.is_model_parallel = True

    model.config.use_cache = False  # incompatible with gradient checkpointing

    if args.use_4bit:
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=args.gradient_checkpointing
        )

    # ── 5. LoRA config ───────────────────────
    # Target all linear layers for maximum expressivity
    # Qwen3 uses: q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )

    # ── 6. Training arguments ────────────────
    training_args = SFTConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        lr_scheduler_type=args.lr_scheduler_type,
        fp16=args.fp16,
        bf16=args.bf16,
        gradient_checkpointing=args.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=args.logging_steps,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        max_length=args.max_length,
        dataset_text_field="text",
        packing=True,         # pack multiple short examples into one sequence for efficiency
        packing_strategy="wrapped", # Prevents `padding_free=True` which flattens the batch and OOMs eager attention
        seed=args.seed,
        report_to="wandb",
        optim="paged_adamw_8bit" if HAS_CUDA and args.use_4bit else "adamw_torch",
        max_grad_norm=0.3,
        dataloader_num_workers=4,
        dataloader_pin_memory=True,
        remove_unused_columns=True,
    )

    # ── 7. Initialize SFTTrainer ─────────────
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        peft_config=lora_config,
        processing_class=tokenizer,
    )

    # Print trainable parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_pct = 100 * trainable_params / total_params
    print(f"\n🔧 Trainable params: {trainable_params:,} / {total_params:,} "
          f"({trainable_pct:.2f}%)\n")
    wandb.config.update({
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_pct": round(trainable_pct, 2),
    })

    # ── 8. Train ─────────────────────────────
    print("🚀 Starting training...")
    train_result = trainer.train()
    print(f"\n✅ Training complete! Metrics: {train_result.metrics}")

    # ── 9. Save ──────────────────────────────
    # Save the LoRA adapter (small, ~50-200MB)
    adapter_dir = os.path.join(args.output_dir, "final_adapter")
    trainer.save_model(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    print(f"💾 Adapter saved to {adapter_dir}")

    # ── 10. Evaluate ─────────────────────────
    print("\n📊 Running evaluation on validation set...")
    eval_metrics = trainer.evaluate()
    print(f"Eval metrics: {eval_metrics}")

    # Log final metrics to W&B
    wandb.log({"final/" + k: v for k, v in eval_metrics.items()})

    # Save metrics locally
    metrics_path = os.path.join(args.output_dir, "train_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump({**train_result.metrics, **eval_metrics}, f, indent=2)
    print(f"📝 Metrics saved to {metrics_path}")

    wandb.finish()


if __name__ == "__main__":
    main()