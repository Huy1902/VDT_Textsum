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
    TrainerCallback,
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
    p.add_argument("--eval_save_every_n_epochs", type=int, default=2,
                    help="Run eval and save checkpoint every N epochs (also always on the last epoch).")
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
    """Convert a single example into the chat-template string."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": example["source_text"]},
        {"role": "assistant", "content": example["target_text"]},
    ]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )
    return {"text": text}


# ──────────────────────────────────────────────
# Callback: eval & save every N epochs
# ──────────────────────────────────────────────
class EveryNEpochCallback(TrainerCallback):
    """Override the default per-epoch eval/save to trigger every N epochs.

    The base Trainer with eval_strategy="epoch" evaluates after *every* epoch.
    This callback suppresses eval/save on intermediate epochs and only allows
    them every ``n`` epochs **and** on the final epoch (so load_best_model_at_end
    always has at least one checkpoint to compare).
    """

    def __init__(self, n: int = 2, total_epochs: int = 3):
        self.n = n
        self.total_epochs = total_epochs

    def on_epoch_end(self, args, state, control, **kwargs):
        epoch = int(round(state.epoch))
        is_last_epoch = epoch >= self.total_epochs
        if epoch % self.n != 0 and not is_last_epoch:
            control.should_evaluate = False
            control.should_save = False
        return control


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
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
        print("⚠ Multi-GPU detected without accelerate. Restricting to GPU 0 to prevent DataParallel crash.")

    # T4 does NOT support bf16 — force fp16
    if HAS_CUDA and args.bf16 and not torch.cuda.is_bf16_supported():
        print("⚠ bf16 not supported on this GPU, falling back to fp16")
        args.bf16 = False
        args.fp16 = True

    # ── Determine main process (for multi-GPU W&B gating) ──
    is_main_process = int(os.environ.get("LOCAL_RANK", 0)) == 0

    # ── 0. Initialize W&B ─────────────────────
    model_short = args.model_name.split("/")[-1]
    run_name = args.wandb_run_name or f"sft-{model_short}-r{args.lora_r}-lr{args.learning_rate}"
    if is_main_process:
        wandb.init(
            project=args.wandb_project,
            name=run_name,
            config=vars(args),
            tags=["sft", "qlora", model_short],
        )
    os.environ["WANDB_PROJECT"] = args.wandb_project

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
    tokenizer.padding_side = "right"

    # ── 2. Load dataset ──────────────────────
    data_files = {
        "train": os.path.join(args.data_dir, "train.jsonl"),
        "validation": os.path.join(args.data_dir, "val.jsonl"),
        "test": os.path.join(args.data_dir, "test.jsonl"),
    }
    dataset = load_dataset("json", data_files=data_files)

    if args.test_samples > 0:
        print(f"\n[TEST MODE] Subsetting datasets to {args.test_samples} samples...")
        for split in dataset.keys():
            n = min(args.test_samples, len(dataset[split]))
            dataset[split] = dataset[split].select(range(n))

    print(f"Dataset loaded: {dataset}")

    dataset = dataset.map(
        lambda ex: format_chat(ex, tokenizer),
        remove_columns=dataset["train"].column_names,
        desc="Formatting chat templates",
    )
    print(f"Sample formatted text (first 500 chars):\n{dataset['train'][0]['text'][:500]}\n")

    # ── 3. Quantization config ───────────────
    bnb_config = None
    if args.use_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            # Use fp16 compute dtype — T4 has 65 TFLOPS fp16 vs 8.1 TFLOPS fp32.
            # The bf16→fp32 recasting guard below (after trainer init) prevents
            # any bf16 tensors from reaching the fp16 GradScaler.
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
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
        # FIX: load as fp32 so no bf16 weights bleed into the gradient pipeline.
        # The 4-bit quantized base weights are stored as NF4 regardless of this flag;
        # only the non-quantized layers (norms, embeddings) and LoRA adapters are
        # affected — keeping them fp32 is consistent and safe on T4.
        torch_dtype=torch.float32,
        trust_remote_code=True,
        attn_implementation="eager",
    )

    if HAS_CUDA and torch.cuda.device_count() > 1:
        model.is_model_parallel = True

    model.config.use_cache = False

    if args.use_4bit:
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=args.gradient_checkpointing
        )

    # ── 5. LoRA config ───────────────────────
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
        logging_strategy="steps",
        logging_steps=args.logging_steps,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=args.save_total_limit,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        max_length=args.max_length,
        dataset_text_field="text",
        packing=True,
        packing_strategy="wrapped",
        seed=args.seed,
        report_to="wandb",
        optim="paged_adamw_8bit" if HAS_CUDA and args.use_4bit else "adamw_torch",
        max_grad_norm=0.3,
        dataloader_num_workers=2,
        dataloader_pin_memory=True,
        remove_unused_columns=True,
        ddp_find_unused_parameters=False,
    )

    # ── 7. Initialize SFTTrainer ─────────────
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        peft_config=lora_config,
        processing_class=tokenizer,
        callbacks=[EveryNEpochCallback(
            n=args.eval_save_every_n_epochs,
            total_epochs=args.num_train_epochs,
        )],
    )

    # FIX: Belt-and-suspenders guard — after PEFT wrapping and SFTTrainer init,
    # cast any remaining bf16 trainable params to fp32 before the first optimizer
    # step. paged_adamw_8bit on some bitsandbytes builds re-casts adapter weights
    # to bf16 during optimizer state init; this ensures the GradScaler only ever
    # sees fp32 or fp16 tensors, never bf16.
    if HAS_CUDA and args.fp16:
        bf16_params = []
        for name, param in trainer.model.named_parameters():
            if param.requires_grad and param.dtype == torch.bfloat16:
                param.data = param.data.to(torch.float32)
                bf16_params.append(name)
        if bf16_params:
            print(f"⚠ Recast {len(bf16_params)} bf16 trainable param(s) → fp32: {bf16_params[:5]}{'...' if len(bf16_params) > 5 else ''}")
        else:
            print("✓ All trainable params are fp32 — no bf16 recasting needed.")

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_pct = 100 * trainable_params / total_params
    print(f"\n🔧 Trainable params: {trainable_params:,} / {total_params:,} "
          f"({trainable_pct:.2f}%)\n")
    if is_main_process:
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
    adapter_dir = os.path.join(args.output_dir, "final_adapter")
    trainer.save_model(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    print(f"💾 Adapter saved to {adapter_dir}")

    # ── 10. Evaluate ─────────────────────────
    print("\n📊 Running evaluation on validation set...")
    eval_metrics = trainer.evaluate()
    print(f"Eval metrics: {eval_metrics}")

    if is_main_process:
        wandb.log({"final/" + k: v for k, v in eval_metrics.items()})

    metrics_path = os.path.join(args.output_dir, "train_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump({**train_result.metrics, **eval_metrics}, f, indent=2)
    print(f"📝 Metrics saved to {metrics_path}")

    if is_main_process:
        wandb.finish()


if __name__ == "__main__":
    main()