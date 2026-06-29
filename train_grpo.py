"""
GRPO alignment for controllable Vietnamese text summarization.

Uses TRL's GRPOTrainer with three composite reward functions:
  - reward_style      : Neural PhoBERT classifier (97% acc) via pilot_scorer/style_reward.py.
                        Only 4 styles used — sinh hoạt/mạng_xã_hội excluded (classifier
                        cannot distinguish it from chính_luận → noisy reward signal).
  - reward_faithfulness: Faithfulness to source (unigram overlap).
  - reward_length     : Summary length band [50–300 chars].

Why the old reward_style was slow / bad
----------------------------------------
  1. Keyword heuristic gave near-zero signal → GRPO could not learn → many wasted steps.
  2. config.json lacked proper id2label → StyleRewardModel returned 0.0 for every sample.
     Fix: patch config.json once with the correct Vietnamese label names (done via
     python3 -c "..." in README), then point --scorer-checkpoint at the directory.

Memory protections for Kaggle T4×2:
  - 4B model  → num_generations=2 (k=2) to prevent OOM
  - 0.6B model → num_generations=4 (k=4)
  - max_completion_length=128 enforced for both models

References
----------
  GRPO    : Shao et al., "DeepSeekMath: Pushing the Limits of Mathematical Reasoning" (2024)
  DoRA    : Liu et al., "DoRA: Weight-Decomposed Low-Rank Adaptation" (ICML 2024)
  QLoRA   : Dettmers et al., "QLoRA: Efficient Finetuning of Quantized LLMs" (NeurIPS 2023)

Usage
-----
  # CPU dry-run (keyword fallback, no scorer needed)
  python train_grpo.py --model-size 0.6b --dry-run

  # Full Kaggle training on T4×2 with neural style scorer
  accelerate launch --num_processes 2 train_grpo.py --model-size 4b \
      --scorer-checkpoint pilot_scorer/models/best_phobert
"""

import os
import re
import sys
import warnings
import argparse
import torch

# Suppress the non-fatal "Tesla T4 does not support bfloat16 compilation natively"
# UserWarning from torch._inductor. This fires because Qwen3's internal graph has
# bf16 ops that the inductor catches even when we explicitly use fp16 for training.
# The warning is informational only — the inductor already falls back gracefully.
warnings.filterwarnings(
    "ignore",
    message=".*does not support bfloat16 compilation natively.*",
    category=UserWarning,
    module=r"torch.*",
)

from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training
from trl import GRPOTrainer, GRPOConfig


def _gpu_supports_bf16() -> bool:
    """Return True only if the current CUDA device natively supports bfloat16.
    Tesla T4 (SM 7.5 / Turing) does NOT — Ampere (SM 8.0+) and Hopper do.
    Avoids the 'does not support bfloat16 compilation natively' UserWarning
    in torch._inductor.
    """
    if not torch.cuda.is_available():
        return False
    if hasattr(torch.cuda, "is_bf16_supported"):
        return torch.cuda.is_bf16_supported()
    major, _ = torch.cuda.get_device_capability()
    return major >= 8

# Neural style scorer (pilot_scorer/style_reward.py)
_SCORER_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pilot_scorer")
if _SCORER_DIR not in sys.path:
    sys.path.insert(0, _SCORER_DIR)
try:
    from style_reward import StyleRewardModel, build_grpo_reward_fn
    _SCORER_AVAILABLE = True
except ImportError:
    _SCORER_AVAILABLE = False


# ──────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────

MODEL_MAP = {
    "0.6b": "Qwen/Qwen3-0.6B",
    "4b":   "Qwen/Qwen3-4B",
}

GRPO_DATA = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "sft_style_data", "grpo_prompts.jsonl"
)

# 4 Vietnamese writing styles used for GRPO training.
# "sinh hoạt" (→ mạng_xã_hội) is EXCLUDED: the PhoBERT classifier cannot
# reliably separate it from chính_luận (80% matrix accuracy, always mispredicted),
# which would inject noisy negative rewards and slow down GRPO convergence.
STYLES = [
    "báo chí",       # journalism / news
    "chính luận",    # political commentary / editorial
    "khoa học",      # scientific / academic
    "hành chính",    # administrative / bureaucratic
]

# Excluded from GRPO — classifier mispredicts this as chính_luận.
STYLE_EXCLUDED = {"sinh hoạt"}

# Mapping from space-separated style names (in prompts) → underscore classifier labels.
_STYLE_TO_LABEL: dict[str, str] = {
    "báo chí":    "báo_chí",
    "chính luận": "chính_luận",
    "hành chính": "hành_chính",
    "khoa học":   "khoa_học",
}

# Fallback keyword lexicon — ONLY used in dry-run (no scorer checkpoint).
# Covers the same 4 active styles; sinh hoạt removed.
STYLE_KEYWORDS: dict[str, list[str]] = {
    "báo chí": [
        "theo", "cho biết", "ngày", "tại", "phóng viên", "nguồn tin",
        "sự kiện", "thông tin", "được biết", "hiện nay",
    ],
    "chính luận": [
        "cần", "phải", "quan điểm", "nhận định", "chủ trương", "chính sách",
        "tư tưởng", "lập trường", "đảng", "nhà nước", "đồng chí",
    ],
    "khoa học": [
        "nghiên cứu", "phương pháp", "kết quả", "thí nghiệm", "phân tích",
        "dữ liệu", "giả thuyết", "mô hình", "kết luận", "tỷ lệ",
    ],
    "hành chính": [
        "quyết định", "căn cứ", "điều", "khoản", "theo quy định",
        "ban hành", "thực hiện", "báo cáo", "công văn", "số",
    ],
}

# Global reward model (set in main() after --scorer-checkpoint is parsed)
_STYLE_REWARD_MODEL: "StyleRewardModel | None" = None


# ──────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="GRPO alignment with composite rewards for Vietnamese summarization"
    )

    # Model
    p.add_argument("--model-size", choices=["0.6b", "4b"], default="4b",
                   help="Qwen3 variant to align")
    p.add_argument("--adapter-path", type=str, default=None,
                   help="Path to SFT DoRA adapter (from sft_dora.py). "
                        "If None, trains from the raw base model.")
    p.add_argument("--scorer-checkpoint", type=str, default=None,
                   help="Path to fine-tuned PhoBERT style classifier "
                        "(pilot_scorer/models/best_phobert). "
                        "If not set, falls back to keyword heuristic (weak signal).")
    p.add_argument("--dry-run", action="store_true",
                   help="CPU dry-run: keyword fallback, 2 rows, num_generations=2, 1 step")

    # Training
    p.add_argument("--num-train-epochs", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=500,
                   help="Max training steps. Kaggle T4×2 budget: ~500 steps "
                        "(~40s/step × 500 = ~5.5h). Set -1 for full epoch.")
    p.add_argument("--grpo-sample-size", type=int, default=2000,
                   help="Subsample N prompts from grpo_prompts.jsonl. "
                        "Full 10K is too slow for Kaggle. Set -1 for all.")
    p.add_argument("--learning-rate", type=float, default=5e-7,
                   help="GRPO learning rate (default: 5e-7)")
    p.add_argument("--beta", type=float, default=0.04,
                   help="KL penalty coefficient (default: 0.04)")
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--per-device-train-batch-size", type=int, default=1)
    p.add_argument("--gradient-accumulation-steps", type=int, default=4)
    p.add_argument("--max-completion-length", type=int, default=128,
                   help="Strict max_new_tokens during generation rollouts (default: 128)")
    # Note: max_prompt_length is handled upstream in prep_grpo_data.py
    # (documents truncated to 1024 tokens before GRPO prompt creation).
    p.add_argument("--logging-steps", type=int, default=10)
    p.add_argument("--save-steps", type=int, default=200)
    p.add_argument("--output-dir", type=str,
                   default="./checkpoints/qwen3-grpo")
    p.add_argument("--seed", type=int, default=42)

    # W&B
    p.add_argument("--wandb-project", type=str, default="vdt-textsum-grpo")
    p.add_argument("--wandb-run-name", type=str, default=None)

    return p.parse_args()


# ──────────────────────────────────────────────
# Reward Functions
# ──────────────────────────────────────────────

def _extract_content(completion) -> str:
    """Extract plain text from a completion.

    In conversational format, completions are lists of message dicts
    e.g. [{"role": "assistant", "content": "..."}].
    In standard format, completions are plain strings.
    """
    if isinstance(completion, list):
        # Conversational format — return the last assistant message content
        for msg in reversed(completion):
            if isinstance(msg, dict) and msg.get("role") == "assistant":
                return msg.get("content", "")
        # Fallback: concatenate all content
        return " ".join(
            msg.get("content", "") for msg in completion
            if isinstance(msg, dict)
        )
    return str(completion)


def _extract_style_from_prompt(prompt) -> str:
    """Extract the target style from the system message in the prompt.

    The prompt is in conversational format: [{"role": "system", "content": "..."},
    {"role": "user", "content": "..."}]. The system message contains the style
    instruction like: "... theo phong cách: khoa học."
    """
    if isinstance(prompt, list):
        for msg in prompt:
            if isinstance(msg, dict) and msg.get("role") == "system":
                content = msg.get("content", "")
                # Pattern from prep_grpo_data.py: "... phong cách: {style}."
                match = re.search(r"phong cách:\s*(.+?)\.?\s*$", content)
                if match:
                    return match.group(1).strip()
    return ""


def _extract_source_text(prompt) -> str:
    """Extract the source document from the user message in the prompt."""
    if isinstance(prompt, list):
        for msg in prompt:
            if isinstance(msg, dict) and msg.get("role") == "user":
                return msg.get("content", "")
    return str(prompt)


def reward_style(completions, prompts, **kwargs) -> list[float]:
    """Reward based on style adherence.

    PRIMARY path  (--scorer-checkpoint provided):
      Uses the fine-tuned PhoBERT classifier (97% accuracy) loaded into
      _STYLE_REWARD_MODEL. Runs a single batched forward pass — much faster
      and provides real gradient signal for GRPO.

    FALLBACK path (dry-run or no checkpoint):
      Lightweight keyword heuristic — usable for syntax checks only.
      Produces near-zero reward on real data; do not use for real training.
    """
    global _STYLE_REWARD_MODEL

    texts  = [_extract_content(c) for c in completions]
    styles = [_extract_style_from_prompt(p) for p in prompts]

    # ── Neural classifier path ────────────────────────────────────────────
    if _STYLE_REWARD_MODEL is not None:
        # Convert space-separated prompt style → underscore classifier label
        labels = [_STYLE_TO_LABEL.get(s, s.replace(" ", "_")) for s in styles]
        # Skip empty texts (return 0.0); score the rest in one batch
        rewards = []
        valid_indices, valid_texts, valid_labels = [], [], []
        for i, (t, lbl) in enumerate(zip(texts, labels)):
            if t.strip():
                valid_indices.append(i)
                valid_texts.append(t)
                valid_labels.append(lbl)
            else:
                rewards.append(0.0)

        if valid_texts:
            scored = _STYLE_REWARD_MODEL.compute_rewards(valid_texts, valid_labels)
            # Re-insert in original order
            scored_iter = iter(scored)
            result = list(rewards)  # already has 0.0s for empty
            # Rebuild full list preserving original positions
            full = [0.0] * len(texts)
            for orig_i, score in zip(valid_indices, scored):
                full[orig_i] = score
            # Merge: fill 0.0 slots (empty texts) already at correct positions
            return full
        return rewards  # all empty

    # ── Keyword fallback ──────────────────────────────────────────────────
    rewards = []
    for text, style in zip(texts, styles):
        text = text.lower()
        if not text.strip() or style not in STYLE_KEYWORDS:
            rewards.append(0.0)
            continue
        keywords = STYLE_KEYWORDS[style]
        hits  = sum(1 for kw in keywords if kw in text)
        ratio = hits / len(keywords)
        rewards.append(min(1.0, ratio * 2.0))
    return rewards


def reward_faithfulness(completions, prompts, **kwargs) -> list[float]:
    """Reward based on faithfulness (extractive overlap).

    Measures unigram precision of the summary against the source document.
    A faithful summary should re-use key terms from the original document.
    This is a lightweight proxy for factuality — no external model needed.

    Returns a reward in [0.0, 1.0].
    """
    rewards = []
    for completion, prompt in zip(completions, prompts):
        summary = _extract_content(completion).lower()
        source = _extract_source_text(prompt).lower()

        if not summary.strip() or not source.strip():
            rewards.append(0.0)
            continue

        # Unigram overlap (precision-oriented)
        summary_tokens = set(summary.split())
        source_tokens = set(source.split())

        if not summary_tokens:
            rewards.append(0.0)
            continue

        overlap = summary_tokens & source_tokens
        precision = len(overlap) / len(summary_tokens)

        # Scale: precision above 0.3 is considered good for abstractive summaries
        # We want to reward extractive faithfulness without punishing paraphrasing
        reward = min(1.0, precision / 0.5)  # 50% unigram precision → full reward
        rewards.append(reward)

    return rewards


def reward_length(completions, **kwargs) -> list[float]:
    """Reward based on summary length.

    Penalizes summaries that are too short (< 20 chars) or too long (> 500 chars).
    Optimal range: 50-300 characters. Returns a reward in [0.0, 1.0].

    This prevents mode collapse to either empty outputs or verbose copying.
    """
    rewards = []
    for completion in completions:
        text = _extract_content(completion)
        length = len(text.strip())

        if length < 20:
            # Too short — likely degenerate
            reward = 0.0
        elif length < 50:
            # Below optimal — linearly ramp up
            reward = (length - 20) / 30.0  # 0.0 at 20, 1.0 at 50
        elif length <= 300:
            # Optimal range — full reward
            reward = 1.0
        elif length <= 500:
            # Above optimal — linearly ramp down
            reward = 1.0 - (length - 300) / 200.0  # 1.0 at 300, 0.0 at 500
        else:
            # Too long — likely copying the source
            reward = 0.0

        rewards.append(reward)

    return rewards


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────

def main():
    args = parse_args()
    model_name = MODEL_MAP[args.model_size]
    is_dry_run = args.dry_run
    has_cuda = torch.cuda.is_available()
    is_main = int(os.environ.get("LOCAL_RANK", 0)) == 0
    # Detect whether the GPU natively supports bf16 (T4 does NOT)
    supports_bf16 = _gpu_supports_bf16()
    compute_dtype = torch.float16  # always safe on T4; bf16 would trigger inductor warnings

    # ── Load neural style scorer (main process only to avoid duplicate VRAM) ──
    global _STYLE_REWARD_MODEL
    if args.scorer_checkpoint and _SCORER_AVAILABLE:
        if is_main:
            scorer_device = "cuda" if has_cuda else "cpu"
            # compile only on CUDA (torch.compile needs Triton)
            _STYLE_REWARD_MODEL = StyleRewardModel.load(
                args.scorer_checkpoint,
                device=scorer_device,
                compile_model=(scorer_device == "cuda"),
            )
            print(f"  ✓ Neural style scorer loaded on {scorer_device}")
    elif not args.scorer_checkpoint:
        print("  ⚠ --scorer-checkpoint not set → using keyword fallback (weak signal)")
        print("    Run with: --scorer-checkpoint pilot_scorer/models/best_phobert")
    else:
        print("  ⚠ style_reward.py not importable → keyword fallback")

    if not is_dry_run and not has_cuda:
        raise RuntimeError(
            "Full training requires CUDA GPU. Use --dry-run for CPU validation."
        )

    # ── Kaggle memory protections ─────────────
    # Strictly limit num_generations based on model size to prevent OOM.
    if is_dry_run:
        num_generations = 2
    elif args.model_size == "4b":
        num_generations = 2   # k=2 — strict limit for 4B on T4×2
    else:  # 0.6b
        num_generations = 4   # k=4 — 0.6B fits more generations

    print("=" * 60)
    print(f"  GRPO Alignment — {model_name}")
    print(f"  SFT Adapter: {args.adapter_path or '(none — raw base model)'}")
    print(f"  Mode: {'DRY-RUN (CPU, 2 rows, 1 step)' if is_dry_run else 'FULL (Kaggle T4)'}")
    print(f"  num_generations (k): {num_generations}")
    print(f"  max_completion_length: {args.max_completion_length}")
    print(f"  beta (KL penalty): {args.beta}")
    print(f"  learning_rate: {args.learning_rate}")
    if has_cuda:
        print(f"  GPU: {torch.cuda.device_count()} × {torch.cuda.get_device_name(0)}")
    print("=" * 60)

    # ── 1. Tokenizer ──────────────────────────
    tokenizer = AutoTokenizer.from_pretrained(
        model_name, trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  # Required for generation in GRPO

    # ── 2. Model ──────────────────────────────
    # GRPO aligns the SFT-finetuned model, not the raw base.
    # Pipeline: Base → SFT (sft_dora.py) → GRPO (this script).
    if is_dry_run:
        # CPU, full precision, no quantization — use smallest model
        dry_run_model = MODEL_MAP["0.6b"]
        model = AutoModelForCausalLM.from_pretrained(
            dry_run_model,
            torch_dtype=torch.float32,
            device_map="cpu",
            trust_remote_code=True,
        )
        # Override tokenizer to match the dry-run model
        tokenizer = AutoTokenizer.from_pretrained(
            dry_run_model, trust_remote_code=True
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"
        # Load SFT adapter if provided (optional for dry-run)
        if args.adapter_path:
            print(f"  Loading SFT adapter: {args.adapter_path}")
            model = PeftModel.from_pretrained(model, args.adapter_path)
            model = model.merge_and_unload()  # Merge for clean GRPO training
            print(f"  ✓ Adapter merged into base model")
    else:
        # 4-bit NF4 quantization for Kaggle T4
        # Use fp16 compute on T4 (bf16 is not natively supported — avoids inductor warnings)
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,  # fp16 on T4, bf16 on Ampere+
            bnb_4bit_use_double_quant=True,
        )
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map={"": local_rank},
            torch_dtype=compute_dtype,       # fp16 on T4 to avoid bf16 inductor warnings
            trust_remote_code=True,
            attn_implementation="sdpa",      # T4 supports SDPA (faster than eager)
        )
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=True
        )
        # Load SFT DoRA adapter from sft_dora.py output
        if args.adapter_path:
            print(f"  Loading SFT adapter: {args.adapter_path}")
            model = PeftModel.from_pretrained(
                model, args.adapter_path, is_trainable=True
            )
            print(f"  ✓ SFT adapter loaded (trainable for GRPO)")
        else:
            print("  ⚠ No --adapter-path provided. Training from raw base model.")

    model.config.use_cache = False

    # ── 3. Dataset ────────────────────────────
    dataset = load_dataset("json", data_files=GRPO_DATA, split="train")
    full_size = len(dataset)

    # Filter out excluded styles (sinh hoạt → mạng_xã_hội) before any split.
    # The 'style' field in grpo_prompts.jsonl holds the space-separated style name.
    pre_filter = len(dataset)
    dataset = dataset.filter(
        lambda row: row["style"] not in STYLE_EXCLUDED,
        desc="Filtering excluded styles",
    )
    dropped = pre_filter - len(dataset)
    if dropped:
        print(f"  Filtered out {dropped:,} rows with excluded styles {STYLE_EXCLUDED}")
    full_size = len(dataset)

    if is_dry_run:
        dataset = dataset.select(range(min(2, len(dataset))))
        print(f"\n  Dry-run dataset: {len(dataset)} rows (4-style, excluded filtered)")
    else:
        # Subsample for Kaggle time budget
        if args.grpo_sample_size > 0 and args.grpo_sample_size < full_size:
            dataset = dataset.shuffle(seed=args.seed).select(
                range(args.grpo_sample_size)
            )
            print(f"\n  GRPO dataset: {len(dataset):,} / {full_size:,} rows "
                  f"(subsampled, 4-style only)")
        else:
            print(f"\n  GRPO dataset: {len(dataset):,} rows (4-style only)")

        # Time estimate
        num_devices = max(1, torch.cuda.device_count())
        micro_batches = len(dataset) // (args.per_device_train_batch_size * num_devices)
        effective_steps = min(micro_batches, args.max_steps) if args.max_steps > 0 else micro_batches
        est_hours = effective_steps * 40 / 3600  # ~40s/step on T4
        print(f"  Estimated steps: {effective_steps:,} (~{est_hours:.1f}h on T4×2)")

    # Rename 'messages' to 'prompt' — TRL GRPOTrainer expects a 'prompt' column
    # for conversational format. The 'style' column is passed through as kwargs
    # to reward functions automatically.
    dataset = dataset.rename_column("messages", "prompt")

    # Sanity check: confirm only 4 active styles remain
    remaining_styles = set(dataset["style"])
    assert remaining_styles <= set(STYLES), \
        f"Unexpected styles in dataset: {remaining_styles - set(STYLES)}"
    print(f"  Active styles: {sorted(remaining_styles)}")
    print(f"  Columns: {dataset.column_names}")
    print(f"  Sample prompt (first msg): {dataset[0]['prompt'][0]}")

    # ── 4. LoRA adapter config ────────────────
    # If an SFT adapter is loaded, we continue training it (no new LoRA).
    # If no adapter, create fresh DoRA layers for GRPO from scratch.
    if args.adapter_path:
        lora_config = None  # Already loaded via PeftModel.from_pretrained
    else:
        lora_config = LoraConfig(
            r=64,
            lora_alpha=128,
            lora_dropout=0.05,
            target_modules="all-linear",
            use_dora=True,
            task_type="CAUSAL_LM",
        )

    # ── 5. GRPO training config ───────────────
    training_args = GRPOConfig(
        output_dir=args.output_dir,

        # ── GRPO core ────────────────────────────────────────────────────────
        num_generations=num_generations,
        max_completion_length=args.max_completion_length,

        # [SPEED] num_iterations=2 (μ in the GRPO paper):
        #   Each expensive generation rollout is reused for 2 gradient update
        #   passes instead of 1. This halves the number of generation calls
        #   needed to reach the same number of gradient steps — the single
        #   biggest throughput lever on T4 where generation dominates (~75% of
        #   step time). Slight trade-off: slightly off-policy on the 2nd pass,
        #   but epsilon clipping keeps it safe.
        num_iterations=1 if is_dry_run else 2,

        # [SPEED] temperature=0.7: narrower sampling → shorter avg completion
        #   length → faster generation; also reduces degenerate long outputs.
        temperature=0.7,

        # [SPEED] static KV-cache: allocate once, reuse across decode steps.
        #   Avoids repeated CUDA malloc/free per token on T4.
        cache_implementation="static",

        # [QUALITY] mask tokens beyond max_completion_length from loss so
        #   truncated completions don't mislead the policy gradient.
        mask_truncated_completions=True,

        beta=args.beta,                        # KL penalty: 0.04
        loss_type="dr_grpo",                   # Dr.GRPO: no length bias

        # Reward weights: [style, faithfulness, length]
        reward_weights=[0.4, 0.4, 0.2],

        # ── Steps / epochs ───────────────────────────────────────────────────
        num_train_epochs=1 if is_dry_run else args.num_train_epochs,
        max_steps=1 if is_dry_run else args.max_steps,

        # ── Batch ────────────────────────────────────────────────────────────
        per_device_train_batch_size=(
            1 if is_dry_run else args.per_device_train_batch_size
        ),
        gradient_accumulation_steps=(
            1 if is_dry_run else args.gradient_accumulation_steps
        ),

        # ── Optimizer ────────────────────────────────────────────────────────
        optim="adamw_torch" if is_dry_run else "paged_adamw_8bit",
        learning_rate=args.learning_rate,      # 5e-7
        warmup_ratio=args.warmup_ratio,
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        max_grad_norm=0.3,

        # ── Precision (fp16 on T4, bf16 on Ampere+) ──────────────────────────
        fp16=False if is_dry_run else (has_cuda and not supports_bf16),
        bf16=False if is_dry_run else (has_cuda and supports_bf16),
        gradient_checkpointing=False if is_dry_run else True,
        gradient_checkpointing_kwargs=(
            None if is_dry_run else {"use_reentrant": False}
        ),

        # ── Logging / save ────────────────────────────────────────────────────
        logging_strategy="steps",
        logging_steps=1 if is_dry_run else args.logging_steps,
        save_strategy="no" if is_dry_run else "steps",
        save_steps=None if is_dry_run else args.save_steps,
        save_total_limit=3,
        # [SPEED] log_completions=False: serializing & logging the generated
        #   text every step adds non-trivial overhead. Log only in dry-run for
        #   pipeline verification; disable in full training for throughput.
        log_completions=is_dry_run,

        # Generation kwargs — disable Qwen3 thinking mode (saves ~50 tokens/call)
        chat_template_kwargs={"enable_thinking": False},

        # ── Misc ─────────────────────────────────────────────────────────────
        seed=args.seed,
        report_to="none" if is_dry_run else "wandb",
        dataloader_num_workers=0 if is_dry_run else 2,
        dataloader_pin_memory=not is_dry_run,
        ddp_find_unused_parameters=False,
    )

    # ── 6. W&B init (full mode only) ─────────
    if not is_dry_run and is_main:
        import wandb
        model_short = model_name.split("/")[-1]
        run_name = args.wandb_run_name or f"grpo-{model_short}"
        wandb.init(
            project=args.wandb_project,
            name=run_name,
            config={
                **vars(args),
                "num_generations": num_generations,
                "reward_weights": [0.4, 0.4, 0.2],
            },
            tags=["grpo", "alignment", model_short],
        )
        os.environ["WANDB_PROJECT"] = args.wandb_project

    # ── 7. Trainer ────────────────────────────
    trainer = GRPOTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        reward_funcs=[reward_style, reward_faithfulness, reward_length],
        peft_config=lora_config,
        processing_class=tokenizer,
    )

    # Guard: recast any bf16 trainable params to fp32 for fp16 GradScaler
    # Only needed when training in fp16 mode on T4 (not bf16 Ampere path)
    if has_cuda and not is_dry_run and not supports_bf16:
        recast = []
        for name, param in trainer.model.named_parameters():
            if param.requires_grad and param.dtype == torch.bfloat16:
                param.data = param.data.to(torch.float16)
                recast.append(name)
        if recast:
            print(f"  Recast {len(recast)} bf16 params → fp16 (T4 does not support bf16)")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"\n  Trainable: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")

    # ── 8. Train ──────────────────────────────
    print("\nStarting GRPO training...\n")
    result = trainer.train()

    if is_dry_run:
        loss = result.metrics.get("train_loss", "N/A")
        print(f"\n{'=' * 60}")
        print(f"  DRY-RUN COMPLETE")
        print(f"  Loss after 1 step: {loss}")
        print(f"  Reward functions verified:")
        print(f"    - reward_style        ✓")
        print(f"    - reward_faithfulness  ✓")
        print(f"    - reward_length        ✓")
        print(f"  Pipeline verified — GRPO shapes and syntax OK.")
        print(f"{'=' * 60}")
    else:
        # Save final adapter + tokenizer
        adapter_dir = os.path.join(args.output_dir, "final_adapter")
        trainer.save_model(adapter_dir)
        tokenizer.save_pretrained(adapter_dir)
        print(f"\n  Adapter saved to {adapter_dir}")
        print(f"  Final metrics: {result.metrics}")

        if is_main:
            import wandb
            wandb.log({"final/" + k: v for k, v in result.metrics.items()})
            wandb.finish()


if __name__ == "__main__":
    main()
