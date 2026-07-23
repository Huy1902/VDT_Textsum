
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
from training_config import parse_args_with_config

# ──────────────────────────────────────────────────────────────────────
# Defaults
# ──────────────────────────────────────────────────────────────────────

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(BASE_DIR, "..", ".."))
DATA_DIR = os.path.join(REPO_ROOT, "data", "vietnamese")
DEFAULT_OUT = os.path.join(REPO_ROOT, "checkpoints", "abstractor")

DEFAULT_MODEL = os.path.join(REPO_ROOT, "models", "Qwen2.5-0.5B-Instruct")


def resolve_model_sources(model: str, tokenizer: str | None, allow_hub: bool):
    """Use local files by default; Hub access must be explicitly enabled."""
    tokenizer = tokenizer or model
    if not allow_hub:
        for name, path in (("model", model), ("tokenizer", tokenizer)):
            if not os.path.isdir(path):
                raise FileNotFoundError(
                    f"Local {name} directory not found: {path}\n"
                    "Copy a complete base checkpoint to the server, or pass "
                    "--allow-hub to explicitly permit a Hugging Face model ID."
                )
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_HUB_OFFLINE"] = "1"
    return model, tokenizer, not allow_hub

SUMMARY_ERROR_GUIDE = """Các lỗi sai cần tránh khi tóm tắt

Văn bản chính luận:
- Làm mất luận đề hoặc trung tính hóa quá mức.
- Khái quát thành lời sáo rỗng hoặc quy kết mạnh hơn nguồn.
- Bỏ mất mạch phản bác, đường dây lý lẽ hoặc lời kêu gọi.
- Sai thuật ngữ, cụm từ chỉ đạo hoặc chủ trương.
- Làm mất đối tượng ca ngợi/phê phán, khía cạnh được khen hoặc cáo buộc cụ thể.

Văn bản khoa học:
- Dùng thuật ngữ không nhất quán hoặc sai thuật ngữ.
- Biến giả thuyết thành kết luận hoặc tương quan thành nhân quả.
- Bỏ qua điều kiện, phương pháp hoặc hạn chế.
- Gộp kết quả với diễn giải.

Văn bản báo chí:
- Không làm nổi bật sự kiện mới hoặc làm mờ thời gian, địa điểm khi nguồn có nêu.
- Không phân biệt sự kiện với phát ngôn hoặc trộn nhiều sự kiện thành một.
- Chọn chi tiết gây sốc thay cho chi tiết quan trọng.
- Lầm bối cảnh thành tin mới hoặc làm sai sắc thái của nguồn.

Văn bản hành chính:
- Dùng đại từ mơ hồ hoặc không làm rõ chủ thể.
- Làm sai quyền, nghĩa vụ, thủ tục, thời hạn hoặc hiệu lực.
- Dùng thuật ngữ không chính xác/không nhất quán.
- Bỏ mất ngoại lệ hoặc điều kiện quan trọng."""


def build_abstractor_messages(example: dict) -> list[dict]:
    """Convert one completed master row into an Abstractor SFT example."""

    criteria = example.get("criteria")
    summary = example.get("summary")
    if not isinstance(criteria, list) or len(criteria) != 12:
        raise ValueError("Each Abstractor example must contain all 12 criteria")
    if not isinstance(summary, str) or not summary.strip():
        raise ValueError("Each Abstractor example must contain a target summary")

    positive_evidence = [
        {
            "criterion_id": row["criterion_id"],
            "question": row["question"],
            "evidence": [span["text"] for span in row["evidence"]],
        }
        for row in criteria
        if row["answer"] == 1
    ]
    user_prompt = f"""Viết một bản tóm tắt tiếng Việt tự nhiên.

Yêu cầu:
- Phong cách đầu ra: {example['style']}.
- Độ dài mục tiêu: khoảng {example['target_len']} từ.
- Ưu tiên thông tin trong bằng chứng chức năng đã được xác nhận.
- Không tự thêm thông tin hoặc slot không có trong nguồn.
- Viết thành một đoạn văn tự nhiên; không dùng nhãn mục, XML hoặc Markdown.
- Trong bảng lỗi bên dưới, chỉ áp dụng phần tương ứng với phong cách yêu cầu.

{SUMMARY_ERROR_GUIDE}

Bằng chứng chức năng:
{json.dumps(positive_evidence, ensure_ascii=False)}

Văn bản nguồn:
{example['text']}"""
    return [
        {
            "role": "system",
            "content": "Bạn là trợ lý tóm tắt văn bản tiếng Việt trung thành và cô đọng.",
        },
        {"role": "user", "content": user_prompt},
        {"role": "assistant", "content": summary.strip()},
    ]


# ──────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="SFT Abstractor — LoRA or full fine-tuning")

    # Model
    p.add_argument("--model",        type=str,   default=DEFAULT_MODEL,
                   help="Local base-model directory")
    p.add_argument("--tokenizer",    type=str,   default=None,
                   help="Optional local tokenizer directory; defaults to --model")
    p.add_argument("--allow-hub",    action="store_true",
                   help="Allow --model/--tokenizer to be downloaded from Hugging Face Hub")
    p.add_argument("--dry-run",      action="store_true",
                   help="CPU sanity check: 1 step, 4 rows, no save")
    p.add_argument("--training-mode", choices=("lora", "full"), default="lora")

    # Data
    p.add_argument("--train-path",   type=str,
                   default=os.path.join(DATA_DIR, "train.jsonl"))
    p.add_argument("--val-path",     type=str,
                   default=os.path.join(DATA_DIR, "val.jsonl"))

    # Training
    p.add_argument("--epochs",       type=int,   default=3)
    p.add_argument("--lr",           type=float, default=1e-4)
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--max-seq-len",  type=int,   default=4096)
    p.add_argument("--batch-size",   type=int,   default=1)
    p.add_argument("--grad-accum",   type=int,   default=16)
    p.add_argument("--logging-steps",type=int,   default=20)
    p.add_argument("--eval-steps",   type=int,   default=200)
    p.add_argument("--save-steps",   type=int,   default=200)
    p.add_argument("--output-dir",   type=str,   default=DEFAULT_OUT)
    p.add_argument("--seed",         type=int,   default=42)
    p.add_argument("--precision", choices=("fp16", "bf16"), default="fp16")
    p.add_argument("--quantization", choices=("none", "4bit"), default="4bit",
                   help="4-bit loading is available only for LoRA")
    p.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction,
                   default=True)
    p.add_argument("--optim", default="paged_adamw_8bit")

    # LoRA / DoRA
    p.add_argument("--lora-r",       type=int,   default=64)
    p.add_argument("--lora-alpha",   type=int,   default=128)
    p.add_argument("--lora-dropout", type=float, default=0.05)

    # W&B
    p.add_argument("--no-wandb",        action="store_true")
    p.add_argument("--wandb-project",   type=str, default="vdt-abstractor-sft")
    p.add_argument("--wandb-run-name",  type=str, default="")

    return parse_args_with_config(p)


# ──────────────────────────────────────────────────────────────────────
# Token length analysis helper
# ──────────────────────────────────────────────────────────────────────

def log_length_stats(dataset_split, tokenizer, max_seq_len: int, name: str = "train"):
    """Print token-length percentiles."""
    lengths = [len(tokenizer.encode(ex["prompt"] + ex["completion"])) for ex in dataset_split.select(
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
    model_name, tokenizer_name, local_files_only = resolve_model_sources(
        args.model, args.tokenizer, args.allow_hub
    )
    model_tag = os.path.basename(os.path.normpath(model_name))
    model_output_dir = os.path.join(args.output_dir, model_tag)

    if not is_dry and not has_cuda:
        raise RuntimeError("Full training requires CUDA. Use --dry-run for CPU check.")
    if args.training_mode == "full" and args.quantization != "none":
        raise ValueError("Full fine-tuning requires --quantization none")

    print("=" * 64)
    print(f"  Abstractor SFT — {model_name}  [{args.training_mode}]")
    print(f"  Loading: {'local only' if local_files_only else 'Hugging Face Hub allowed'}")
    print(f"  Mode : {'DRY-RUN (CPU, 4 rows, 1 step)' if is_dry else 'FULL'}")
    if has_cuda:
        print(f"  GPU  : {torch.cuda.device_count()} × {torch.cuda.get_device_name(0)}")
    print(f"  max_seq_len={args.max_seq_len}")
    print("=" * 64)

    # Model & Tokenizer
    print("\n[1/6] Loading tokenizer …")
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_name,
        trust_remote_code=True,
        local_files_only=local_files_only,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # ── 2. Model ──────────────────────────────────────────────────────
    print(f"[2/6] Loading model ({model_name}) …")
    if is_dry:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float32,
            device_map="cpu",
            trust_remote_code=True,
            local_files_only=local_files_only,
        )
    elif args.quantization == "4bit":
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
            trust_remote_code=True,
            local_files_only=local_files_only,
            attn_implementation="eager",
        )
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=args.gradient_checkpointing
        )
    else:
        dtype = torch.bfloat16 if args.precision == "bf16" else torch.float16
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            device_map={"": int(os.environ.get("LOCAL_RANK", 0))},
            trust_remote_code=True,
            local_files_only=local_files_only,
            attn_implementation="eager",
        )
    model.config.use_cache = False
    if not is_dry and args.gradient_checkpointing and args.quantization == "none":
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )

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
        messages = build_abstractor_messages(example)
        prompt = tokenizer.apply_chat_template(
            messages[:-1], tokenize=False, add_generation_prompt=True
        )
        completion = messages[-1]["content"] + tokenizer.eos_token
        return {"prompt": prompt, "completion": completion}

    dataset = dataset.map(
        _fmt,
        remove_columns=dataset["train"].column_names,
        desc="Applying chat template",
    )

    if is_main and not is_dry:
        sample = dataset["train"][0]
        print(f"\n  Prompt (first 400 chars):\n  {sample['prompt'][:400]}…")
        print(f"\n  Completion:\n  {sample['completion'][:300]}…")
        log_length_stats(dataset["train"], tokenizer, args.max_seq_len, "train")
        if len(dataset["validation"]) > 0:
            log_length_stats(dataset["validation"], tokenizer, args.max_seq_len, "val")
        print()

    # ── 4. LoRA / DoRA config ─────────────────────────────────────────
    lora_config = None
    if args.training_mode == "lora":
        print("[4/6] Configuring LoRA adapter …")
        lora_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules="all-linear",
            task_type="CAUSAL_LM",
        )
    else:
        print("[4/6] Full fine-tuning: all model parameters are trainable.")

    # ── 5. W&B ────────────────────────────────────────────────────────
    use_wandb = not args.no_wandb and not is_dry and is_main
    if use_wandb:
        try:
            import wandb
            run_name = args.wandb_run_name or f"abstractor-{model_tag}-{args.training_mode}"
            wandb.init(
                project=args.wandb_project,
                name=run_name,
                config=vars(args),
                tags=["sft", "abstractor", args.training_mode, model_tag],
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
        output_dir=model_output_dir,
        max_length=args.max_seq_len,
        packing=False,
        completion_only_loss=True,

        num_train_epochs=1 if is_dry else args.epochs,
        max_steps=1 if is_dry else -1,

        per_device_train_batch_size=1 if is_dry else args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=1 if is_dry else args.grad_accum,

        optim="adamw_torch" if is_dry else args.optim,
        learning_rate=args.lr,
        warmup_ratio=args.warmup_ratio,
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        max_grad_norm=0.3,

        fp16=False if is_dry else args.precision == "fp16",
        bf16=False if is_dry else args.precision == "bf16",
        gradient_checkpointing=False if is_dry else args.gradient_checkpointing,
        gradient_checkpointing_kwargs=(
            {"use_reentrant": False}
            if not is_dry and args.gradient_checkpointing else None
        ),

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

        seed=args.seed,
        report_to="none" if (is_dry or not use_wandb) else "wandb",
        dataloader_num_workers=0 if is_dry else 2,
        dataloader_pin_memory=not is_dry,
        remove_unused_columns=True,
        ddp_find_unused_parameters=False,
    )

    # ── 7. Initialize Trainer ─────────────────────────────────────────
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"] if len(dataset["validation"]) > 0 else None,
        peft_config=lora_config,
        processing_class=tokenizer,
    )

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

    # ── 8. Train ──────────────────────────────────────────────────────
    print("Starting training …\n")
    result = trainer.train()

    if is_dry:
        print(f"\n{'=' * 64}")
        print(f"  DRY-RUN COMPLETE")
        print(f"  Loss after 1 step: {result.metrics.get('train_loss', 'N/A')}")
        print(f"  Pipeline verified — OK.")
        print(f"{'=' * 64}")
        return

    # ── 9. Save ───────────────────────────────────────────────────────
    final_dir = os.path.join(
        model_output_dir,
        "final_adapter" if args.training_mode == "lora" else "final_model",
    )
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)
    print(f"\n✅  {'Adapter' if args.training_mode == 'lora' else 'Model'} saved → {final_dir}")
    print(f"   Final metrics: {result.metrics}")

    if use_wandb and is_main:
        import wandb
        wandb.log({"final/" + k: v for k, v in result.metrics.items()})
        wandb.finish()


if __name__ == "__main__":
    main()
