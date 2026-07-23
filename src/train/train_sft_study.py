#!/usr/bin/env python3
"""Train one or all cells in the Direct/Full x Natural/Annotated SFT matrix."""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from sft_study import (  # noqa: E402
    BACKBONES,
    DEFAULT_CHECKPOINT_ROOT,
    DEFAULT_SPLIT_DIR,
    EXPERIMENTS,
    build_messages,
    experiment_matrix,
    experiment_metadata,
    read_jsonl,
    run_name,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=[*EXPERIMENTS, "all"], default="all")
    parser.add_argument("--backbone", choices=[*BACKBONES, "all"], default="all")
    parser.add_argument(
        "--model",
        help="Override model path/ID; valid only when one --backbone is selected",
    )
    parser.add_argument(
        "--model-root",
        type=Path,
        help="Directory containing local model folders named like the Hub model basename",
    )
    parser.add_argument("--allow-hub", action="store_true")
    parser.add_argument("--train-file", type=Path, default=DEFAULT_SPLIT_DIR / "train.jsonl")
    parser.add_argument("--val-file", type=Path, default=DEFAULT_SPLIT_DIR / "val.jsonl")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_CHECKPOINT_ROOT)
    parser.add_argument("--training-mode", choices=["lora", "full"], default="lora")
    parser.add_argument("--quantization", choices=["none", "4bit"], default="4bit")
    parser.add_argument("--precision", choices=["fp16", "bf16"], default="bf16")
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation", type=int, default=16)
    parser.add_argument("--max-seq-length", type=int, default=4096)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--eval-steps", type=int, default=100)
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=128)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--optim", default="paged_adamw_8bit")
    parser.add_argument("--wandb-project", default="vdt-sft-study")
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate formatting/model integration with at most 4 train rows and one step",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="Print the selected configurations and exit without loading models",
    )
    return parser.parse_args()


def selected_runs(args: argparse.Namespace) -> list[tuple[str, object]]:
    runs = experiment_matrix()
    if args.backbone != "all":
        runs = [run for run in runs if run[0] == args.backbone]
    if args.experiment != "all":
        runs = [run for run in runs if run[1].experiment_id == args.experiment]
    return runs


def resolve_model(args: argparse.Namespace, backbone_key: str) -> tuple[str, bool]:
    if args.model:
        if args.backbone == "all":
            raise ValueError("--model requires one explicit --backbone")
        source = args.model
    elif args.model_root:
        source = str(args.model_root / BACKBONES[backbone_key].split("/")[-1])
    else:
        source = BACKBONES[backbone_key]

    local = Path(source).expanduser().is_dir()
    if not local and not args.allow_hub:
        raise FileNotFoundError(
            f"Local model not found: {source}. Use --model/--model-root or explicitly "
            "allow Hugging Face access with --allow-hub."
        )
    return source, local


def format_dataset(
    records: list[dict], tokenizer, experiment, *, limit: int | None = None
):
    from datasets import Dataset

    if limit is not None:
        records = records[:limit]
    formatted = []
    for record in records:
        messages = build_messages(record, experiment, include_target=True)
        prompt = tokenizer.apply_chat_template(
            messages[:-1],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        formatted.append(
            {"prompt": prompt, "completion": messages[-1]["content"] + tokenizer.eos_token}
        )
    return Dataset.from_list(formatted)


def train_one(
    args: argparse.Namespace,
    backbone_key: str,
    experiment,
    train_records: list[dict],
    val_records: list[dict],
) -> None:
    import torch
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    model_source, local_files_only = resolve_model(args, backbone_key)
    name = run_name(backbone_key, experiment.experiment_id)
    run_dir = args.output_root / name
    print(f"\n{'=' * 72}\n{name}: {model_source}\n{'=' * 72}")

    tokenizer = AutoTokenizer.from_pretrained(
        model_source,
        trust_remote_code=True,
        local_files_only=local_files_only,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    train_dataset = format_dataset(
        train_records, tokenizer, experiment, limit=4 if args.dry_run else None
    )
    val_dataset = format_dataset(
        val_records, tokenizer, experiment, limit=2 if args.dry_run else None
    )

    if args.training_mode == "full" and args.quantization != "none":
        raise ValueError("Full fine-tuning requires --quantization none")
    if not args.dry_run and not torch.cuda.is_available():
        raise RuntimeError("Training requires CUDA; use --dry-run for a CPU integration check")

    dtype = torch.bfloat16 if args.precision == "bf16" else torch.float16
    model_kwargs = {
        "trust_remote_code": True,
        "local_files_only": local_files_only,
        "attn_implementation": "eager",
    }
    if args.dry_run:
        model_kwargs.update(torch_dtype=torch.float32, device_map="cpu")
    elif args.quantization == "4bit":
        model_kwargs.update(
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=dtype,
                bnb_4bit_use_double_quant=True,
            ),
            device_map={"": int(os.environ.get("LOCAL_RANK", 0))},
        )
    else:
        model_kwargs.update(
            torch_dtype=dtype,
            device_map={"": int(os.environ.get("LOCAL_RANK", 0))},
        )
    model = AutoModelForCausalLM.from_pretrained(model_source, **model_kwargs)
    model.config.use_cache = False
    if args.quantization == "4bit" and not args.dry_run:
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=args.gradient_checkpointing
        )

    peft_config = None
    if args.training_mode == "lora":
        peft_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules="all-linear",
            task_type="CAUSAL_LM",
        )

    report_to = "none" if args.no_wandb or args.dry_run else "wandb"
    if report_to == "wandb":
        import wandb

        os.environ["WANDB_PROJECT"] = args.wandb_project
        wandb.init(
            project=args.wandb_project,
            name=name,
            config=experiment_metadata(backbone_key, experiment),
            tags=[
                "sft-study",
                backbone_key,
                experiment.input_design,
                experiment.output_target,
            ],
            reinit=True,
        )
    config = SFTConfig(
        output_dir=str(run_dir),
        run_name=name,
        max_length=args.max_seq_length,
        packing=False,
        completion_only_loss=True,
        num_train_epochs=1 if args.dry_run else args.epochs,
        max_steps=1 if args.dry_run else -1,
        per_device_train_batch_size=1 if args.dry_run else args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=1 if args.dry_run else args.gradient_accumulation,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type="cosine",
        weight_decay=0.01,
        max_grad_norm=0.3,
        optim="adamw_torch" if args.dry_run else args.optim,
        fp16=False if args.dry_run else args.precision == "fp16",
        bf16=False if args.dry_run else args.precision == "bf16",
        gradient_checkpointing=False if args.dry_run else args.gradient_checkpointing,
        gradient_checkpointing_kwargs=(
            {"use_reentrant": False}
            if args.gradient_checkpointing and not args.dry_run
            else None
        ),
        logging_steps=1 if args.dry_run else args.logging_steps,
        eval_strategy="no" if args.dry_run else "steps",
        eval_steps=None if args.dry_run else args.eval_steps,
        save_strategy="no" if args.dry_run else "steps",
        save_steps=None if args.dry_run else args.save_steps,
        save_total_limit=2,
        load_best_model_at_end=not args.dry_run,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        seed=args.seed,
        report_to=report_to,
        remove_unused_columns=True,
        ddp_find_unused_parameters=False,
    )
    trainer = SFTTrainer(
        model=model,
        args=config,
        train_dataset=train_dataset,
        eval_dataset=None if args.dry_run else val_dataset,
        peft_config=peft_config,
        processing_class=tokenizer,
    )
    result = trainer.train()
    print(f"{name} train_loss={result.metrics.get('train_loss')}")

    if not args.dry_run:
        final_name = "final_adapter" if args.training_mode == "lora" else "final_model"
        final_dir = run_dir / final_name
        trainer.save_model(str(final_dir))
        tokenizer.save_pretrained(str(final_dir))
        metadata = {
            **experiment_metadata(backbone_key, experiment),
            "training_mode": args.training_mode,
            "quantization": args.quantization,
            "seed": args.seed,
            "train_file": str(args.train_file.resolve()),
            "val_file": str(args.val_file.resolve()),
            "train_examples": len(train_dataset),
            "val_examples": len(val_dataset),
            "hyperparameters": {
                "epochs": args.epochs,
                "learning_rate": args.learning_rate,
                "batch_size": args.batch_size,
                "gradient_accumulation": args.gradient_accumulation,
                "max_seq_length": args.max_seq_length,
                "warmup_ratio": args.warmup_ratio,
                "lora_r": args.lora_r,
                "lora_alpha": args.lora_alpha,
                "lora_dropout": args.lora_dropout,
            },
            "metrics": result.metrics,
        }
        with (final_dir / "study_config.json").open("w", encoding="utf-8") as file:
            json.dump(metadata, file, ensure_ascii=False, indent=2)
        print(f"Saved {final_dir}")

    if report_to == "wandb":
        import wandb

        wandb.finish()
    del trainer, model, tokenizer, train_dataset, val_dataset
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    args = parse_args()
    runs = selected_runs(args)
    if args.list:
        for backbone_key, experiment in runs:
            print(
                f"{run_name(backbone_key, experiment.experiment_id):38s} "
                f"{BACKBONES[backbone_key]}"
            )
        return
    train_records = read_jsonl(args.train_file)
    val_records = read_jsonl(args.val_file)
    if not train_records or not val_records:
        raise ValueError("Both train and validation splits must be non-empty")
    for backbone_key, experiment in runs:
        train_one(args, backbone_key, experiment, train_records, val_records)


if __name__ == "__main__":
    main()
