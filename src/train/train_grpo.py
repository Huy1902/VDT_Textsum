
import os
import sys
import warnings
import argparse
import logging

import torch
import wandb
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training
from trl import GRPOTrainer, GRPOConfig

from grpo_reward_adapter import GRPORewardAdapter, StepCounterCallback
from reward_function import RewardConfig

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

warnings.filterwarnings(
    "ignore",
    message=".*does not support bfloat16 compilation natively.*",
    category=UserWarning,
    module=r"torch.*",
)

MODEL_MAP = {
    "0.6b": "Qwen/Qwen3-0.6B",
    "4b":   "Qwen/Qwen3-4B",
    "32b":  "Qwen/Qwen3-32B",
}


def _gpu_supports_bf16() -> bool:
    if not torch.cuda.is_available():
        return False
    if hasattr(torch.cuda, "is_bf16_supported"):
        return torch.cuda.is_bf16_supported()
    major, _ = torch.cuda.get_device_capability()
    return major >= 8


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="GRPO alignment for Vietnamese summarization (Model 3 Abstractor)"
    )
    p.add_argument(
        "--model-size", choices=list(MODEL_MAP.keys()), default="4b",
        help="Qwen3 model size to fine-tune."
    )
    p.add_argument(
        "--adapter-path", type=str, default=None,
        help="Path to an existing DoRA/LoRA adapter to resume from (optional)."
    )
    p.add_argument(
        "--scorer-checkpoint",
        type=str,
        default="classifier_checkpoints/best_xlmr",
        help="Path to the frozen PhoBERT/XLM-R style classifier checkpoint.",
    )
    p.add_argument(
        "--classifier-device",
        type=str,
        default="cpu",
        help="Device for the style classifier.",
    )
    p.add_argument(
        "--dataset",
        type=str,
        default="sft_style_data/grpo_prompts_with_plans.jsonl",
        help="Path to JSONL with pre-generated plans.",
    )
    p.add_argument("--num-train-epochs", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=500)
    p.add_argument("--learning-rate", type=float, default=5e-7)
    p.add_argument(
        "--beta",
        type=float,
        default=0.04,
        help="KL penalty coefficient.",
    )
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--per-device-train-batch-size", type=int, default=1)
    p.add_argument("--gradient-accumulation-steps", type=int, default=4)
    p.add_argument(
        "--max-completion-length",
        type=int,
        default=256,
        help="Max tokens for generated completions during GRPO rollout.",
    )
    p.add_argument(
        "--num-generations",
        type=int,
        default=4,
        help="Number of completions G to generate per prompt.",
    )
    p.add_argument("--output-dir", type=str, default="./checkpoints/qwen3-grpo-abstractor")
    p.add_argument(
        "--curriculum-steps",
        type=int,
        default=500,
        help="Number of steps for structure weight curriculum.",
    )
    p.add_argument("--wandb-project", type=str, default="vdt-textsum-grpo-abstractor")
    p.add_argument("--wandb-run-name", type=str, default=None)

    return p.parse_args()


def main() -> None:
    args = parse_args()
    model_name = MODEL_MAP[args.model_size]

    has_cuda = torch.cuda.is_available()
    is_main_process = int(os.environ.get("LOCAL_RANK", 0)) == 0
    supports_bf16 = _gpu_supports_bf16()
    compute_dtype = torch.bfloat16 if supports_bf16 else torch.float16

    logger.info("GRPO Abstractor Training: %s", model_name)

    if is_main_process:
        wandb.init(
            project=args.wandb_project,
            name=args.wandb_run_name,
            config=vars(args),
            tags=["grpo", "abstractor", args.model_size],
        )

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=compute_dtype,
        trust_remote_code=True,
        attn_implementation="sdpa",
        tie_word_embeddings=False,
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    if args.adapter_path:
        model = PeftModel.from_pretrained(model, args.adapter_path, is_trainable=True)
        lora_config = None
    else:
        lora_config = LoraConfig(
            r=64,
            lora_alpha=128,
            lora_dropout=0.05,
            target_modules="all-linear",
            use_dora=True,
            task_type="CAUSAL_LM",
        )
    model.config.use_cache = False

    def _align_device_hook(module, args, kwargs):
        new_args = tuple(a.to(module.weight.device) if isinstance(a, torch.Tensor) else a for a in args)
        return new_args, kwargs
    model.get_input_embeddings().register_forward_pre_hook(_align_device_hook, with_kwargs=True)

    unwrapped = model.base_model.model if hasattr(model, "base_model") else model
    if hasattr(unwrapped, "model") and hasattr(unwrapped.model, "rotary_emb"):
        def _align_rotary_hook(module, args, kwargs):
            device = module.inv_freq.device
            new_args = tuple(a.to(device) if isinstance(a, torch.Tensor) else a for a in args)
            new_kwargs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in kwargs.items()}
            return new_args, new_kwargs
        unwrapped.model.rotary_emb.register_forward_pre_hook(_align_rotary_hook, with_kwargs=True)

    if hasattr(unwrapped, "model") and hasattr(unwrapped.model, "layers"):
        def _move_to_device(obj, device):
            if isinstance(obj, torch.Tensor):
                return obj.to(device)
            elif isinstance(obj, dict):
                return {k: _move_to_device(v, device) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [_move_to_device(v, device) for v in obj]
            elif isinstance(obj, tuple):
                return tuple(_move_to_device(v, device) for v in obj)
            return obj

        for layer in unwrapped.model.layers:
            def _align_layer_args_hook(module, args, kwargs):
                device = next(module.parameters()).device
                return _move_to_device(args, device), _move_to_device(kwargs, device)
            layer.register_forward_pre_hook(_align_layer_args_hook, with_kwargs=True)

    dataset = load_dataset("json", data_files=args.dataset, split="train")

    if "messages" in dataset.column_names:
        dataset = dataset.rename_column("messages", "prompt")
    elif "prompt" not in dataset.column_names:
        raise ValueError("Dataset must have 'messages' or 'prompt' column.")

    for required_col in ["style", "target_structure", "plan"]:
        if required_col not in dataset.column_names:
            raise ValueError(f"Missing column: {required_col}")

    reward_cfg = RewardConfig(curriculum_steps=args.curriculum_steps)
    adapter = GRPORewardAdapter(
        classifier_path=args.scorer_checkpoint,
        cfg=reward_cfg,
        classifier_device=args.classifier_device,
        log_to_wandb=is_main_process,
    )

    step_counter = StepCounterCallback()

    grpo_config = GRPOConfig(
        output_dir=args.output_dir,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        temperature=0.7,
        beta=args.beta,
        loss_type="dr_grpo",
        num_iterations=2,
        mask_truncated_completions=True,
        cache_implementation="static",
        num_train_epochs=args.num_train_epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        optim="paged_adamw_8bit",
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        max_grad_norm=0.3,
        fp16=not supports_bf16,
        bf16=supports_bf16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_strategy="steps",
        logging_steps=1,
        save_strategy="steps",
        save_steps=100,
        save_total_limit=3,
        report_to="wandb" if is_main_process else "none",
        chat_template_kwargs={"enable_thinking": False},
    )

    trainer = GRPOTrainer(
        model=model,
        args=grpo_config,
        train_dataset=dataset,
        reward_funcs=[adapter.get_rewards],
        peft_config=lora_config,
        processing_class=tokenizer,
        callbacks=[step_counter],
    )

    if has_cuda and not supports_bf16:
        patched = 0
        for name, param in trainer.model.named_parameters():
            if param.requires_grad and param.dtype == torch.bfloat16:
                param.data = param.data.to(torch.float16)
                patched += 1
        if patched:
            logger.warning("Patched %d bfloat16 trainable params → float16.", patched)

    trainer.train()

    # ── Save ───────────────────────────────────────────────────────────────────
    adapter_dir = os.path.join(args.output_dir, "final_adapter")
    trainer.save_model(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    logger.info("Adapter saved to %s", adapter_dir)

    if is_main_process:
        wandb.finish()


if __name__ == "__main__":
    main()
