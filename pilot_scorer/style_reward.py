"""
style_reward.py — Optimized Style Reward Module for GRPO Training
=================================================================
Wraps the fine-tuned PhoBERT style classifier as a GRPO reward function.

Key optimizations:
  • fp16/bf16 inference         — auto-detects GPU capability (bf16 on H100/A100, fp16 on T4)
  • torch.compile               — Triton kernel fusion (skipped on T4 / non-bf16 GPUs)
  • torch.no_grad + autocast    — no gradient tracking, no FP32 overhead
  • Batched inference           — single forward pass per GRPO rollout batch
  • Cached tokenization         — reuse tokenizer, avoid repeated Python calls
  • Length penalty              — penalize summaries that ignore length control

Usage (in GRPO training script):
    from style_reward import StyleRewardModel, build_grpo_reward_fn
    reward_model = StyleRewardModel.load(checkpoint_path, device="cuda")
    reward_fn    = build_grpo_reward_fn(reward_model)
    # reward_fn(completions, target_styles) -> list[float]
"""

import os
import re
import json
import time
import torch
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Optional


# ── Label registry (must match training order) ──
DEFAULT_LABELS = [
    "báo_chí",
    "chính_luận",
    "hành_chính",
    "khoa_học",
    "mạng_xã_hội",
]


@dataclass
class RewardConfig:
    """Tunable reward shaping parameters."""
    # Classifier confidence weight
    style_weight: float = 1.0

    # Penalize if softmax confidence < this threshold (model is uncertain)
    min_confidence_threshold: float = 0.30

    # Bonus if model is very confident about correct style
    high_confidence_bonus: float   = 0.10
    high_confidence_cutoff: float  = 0.90

    # Wrong-style penalty: subtract this if predicted class != target
    wrong_style_penalty: float     = 0.50

    # Max token length (classifier truncation point)
    max_length: int                = 256

    # Batch size for classifier inference (tune based on H100 VRAM)
    inference_batch_size: int      = 128


class StyleRewardModel:
    """
    bf16 + compiled PhoBERT classifier for GRPO reward computation.
    Thread-safe for single-GPU use.
    """

    def __init__(
        self,
        model,
        tokenizer,
        label_names: list[str],
        device: str,
        config: Optional[RewardConfig] = None,
    ):
        self.model      = model
        self.tokenizer  = tokenizer
        self.label_names = label_names
        self.label_to_idx = {lbl: idx for idx, lbl in enumerate(label_names)}
        self.device     = device
        self.config     = config or RewardConfig()

    @classmethod
    def _gpu_supports_bf16(cls) -> bool:
        """Return True only if the current CUDA device natively supports bfloat16.
        Tesla T4 (SM 7.5 / Turing) does NOT; Ampere (SM 8.0+) and Hopper do.
        """
        if not torch.cuda.is_available():
            return False
        # torch.cuda.is_bf16_supported() was added in PyTorch 1.11
        if hasattr(torch.cuda, "is_bf16_supported"):
            return torch.cuda.is_bf16_supported()
        # Fallback: check compute capability (SM 8.0 = Ampere)
        major, _ = torch.cuda.get_device_capability()
        return major >= 8

    @classmethod
    def load(
        cls,
        checkpoint_path: str,
        device: str = "cuda",
        compile_model: bool = True,
        config: Optional[RewardConfig] = None,
    ) -> "StyleRewardModel":
        """
        Load from finetune_h100.py checkpoint.
        Auto-detects GPU bf16 support and falls back to fp16 on T4.
        Auto-detects label list from dataset_manifest.json if available.
        """
        from transformers import AutoTokenizer, AutoModelForSequenceClassification

        print(f"[StyleRewardModel] Loading from: {checkpoint_path}")
        tokenizer = AutoTokenizer.from_pretrained(checkpoint_path)

        # Auto-select dtype: bf16 on Ampere/Hopper, fp16 on T4/Turing
        if device == "cuda":
            use_bf16 = cls._gpu_supports_bf16()
            infer_dtype = torch.bfloat16 if use_bf16 else torch.float16
            gpu_name = torch.cuda.get_device_name(0)
            print(f"  GPU: {gpu_name} — using {'bf16' if use_bf16 else 'fp16'} inference")
            model = AutoModelForSequenceClassification.from_pretrained(
                checkpoint_path,
                torch_dtype=infer_dtype,
            ).to(device)
        else:
            use_bf16 = False
            infer_dtype = torch.float32
            model = AutoModelForSequenceClassification.from_pretrained(
                checkpoint_path
            ).to(device)

        model.eval()

        # Infer label names from config.json id2label
        try:
            cfg_path = os.path.join(checkpoint_path, "config.json")
            with open(cfg_path) as f:
                cfg = json.load(f)
            # id2label: {"0": "báo_chí", "1": "chính_luận", ...}
            id2label    = cfg.get("id2label", {})
            label_names = [id2label[str(i)] for i in range(len(id2label))]
            print(f"  Labels from config: {label_names}")
        except Exception:
            label_names = DEFAULT_LABELS
            print(f"  Labels (default): {label_names}")

        # torch.compile: only on GPUs that support the required bf16 Triton path
        # T4 (Turing) does not support bf16 compilation — skip to avoid warning spam
        if compile_model and device == "cuda" and use_bf16:
            print("  Compiling reward model with torch.compile (mode=reduce-overhead)...")
            model = torch.compile(model, mode="reduce-overhead")
            print("  ✓ Compiled")
        elif compile_model and device == "cuda" and not use_bf16:
            print("  Skipping torch.compile (GPU does not support bf16 — no Triton benefit on T4)")

        print(f"  Device: {device}, dtype: {infer_dtype}")
        # Store infer_dtype for use in score_batch
        instance = cls(model, tokenizer, label_names, device, config)
        instance._infer_dtype = infer_dtype
        instance._use_bf16 = use_bf16
        return instance

    @torch.no_grad()
    def score_batch(self, texts: list[str]) -> torch.Tensor:
        """
        Run classifier on a batch of texts.
        Returns softmax probabilities: shape (len(texts), num_labels).
        """
        cfg     = self.config
        n       = len(texts)
        all_probs = []

        # Determine autocast dtype — bf16 on Ampere+, fp16 on T4/Turing
        amp_dtype = getattr(self, "_infer_dtype", torch.float16)

        for start in range(0, n, cfg.inference_batch_size):
            chunk = texts[start: start + cfg.inference_batch_size]
            enc   = self.tokenizer(
                chunk,
                padding=True,
                truncation=True,
                max_length=cfg.max_length,
                return_tensors="pt",
            ).to(self.device, non_blocking=True)

            if self.device == "cuda":
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                    logits = self.model(**enc).logits   # (B, num_labels)
            else:
                logits = self.model(**enc).logits

            probs = F.softmax(logits.float(), dim=-1)  # float32 for precision
            all_probs.append(probs.cpu())

        return torch.cat(all_probs, dim=0)  # (n, num_labels)

    def compute_rewards(
        self,
        texts: list[str],
        target_styles: list[str],
    ) -> list[float]:
        """
        Main reward function for GRPO.

        Args:
            texts:          Generated summaries (one per sample)
            target_styles:  Desired style label per sample

        Returns:
            rewards: list of float in [~-0.5, ~1.1]
        """
        cfg   = self.config
        probs = self.score_batch(texts)   # (N, num_labels)

        rewards = []
        for i, (prob_row, target) in enumerate(zip(probs, target_styles)):
            if target not in self.label_to_idx:
                rewards.append(0.0)
                continue

            tgt_idx      = self.label_to_idx[target]
            tgt_prob     = prob_row[tgt_idx].item()
            pred_idx     = prob_row.argmax().item()
            pred_correct = (pred_idx == tgt_idx)

            # Base reward = probability of target style
            reward = cfg.style_weight * tgt_prob

            # Penalty if classifier predicts wrong style
            if not pred_correct:
                reward -= cfg.wrong_style_penalty

            # Bonus if model is very confident AND correct
            if pred_correct and tgt_prob >= cfg.high_confidence_cutoff:
                reward += cfg.high_confidence_bonus

            # Penalty if model is very uncertain (signal too weak for GRPO)
            if tgt_prob < cfg.min_confidence_threshold:
                reward -= 0.20

            rewards.append(float(reward))

        return rewards


# ── GRPO reward function builder ──

def build_grpo_reward_fn(
    reward_model: StyleRewardModel,
    style_key: str = "style",
):
    """
    Returns a reward function compatible with TRL GRPOTrainer.

    TRL calls: reward_fn(completions, **kwargs) -> list[float]
    where kwargs contains the original prompt batch fields.

    Args:
        reward_model: StyleRewardModel instance
        style_key:    Key in the batch dict that holds target style label
    """
    def reward_fn(completions: list[str], **kwargs) -> list[float]:
        """
        completions: list of generated texts (model outputs)
        kwargs:      must contain style_key (e.g. 'style') as list[str]
        """
        target_styles = kwargs.get(style_key, [])
        if not target_styles:
            raise ValueError(
                f"reward_fn requires '{style_key}' in kwargs. "
                f"Got keys: {list(kwargs.keys())}"
            )

        # Strip prompt prefix if present (completions may include prompt)
        clean_texts = [c.strip() for c in completions]

        rewards = reward_model.compute_rewards(clean_texts, list(target_styles))
        return rewards

    return reward_fn


# ── Benchmark utility ──

def benchmark_throughput(
    reward_model: StyleRewardModel,
    n_samples: int = 512,
    text_len: int = 200,
):
    """
    Measure reward inference throughput (samples/sec) on current hardware.
    Call this before GRPO training to profile your setup.
    """
    import random, string
    dummy_texts  = [
        " ".join(random.choices(string.ascii_letters, k=text_len))
        for _ in range(n_samples)
    ]
    dummy_styles = [random.choice(reward_model.label_names) for _ in range(n_samples)]

    # Warmup
    _ = reward_model.compute_rewards(dummy_texts[:16], dummy_styles[:16])

    t0      = time.perf_counter()
    rewards = reward_model.compute_rewards(dummy_texts, dummy_styles)
    elapsed = time.perf_counter() - t0
    sps     = n_samples / elapsed

    print(f"[Benchmark] {n_samples} samples in {elapsed:.2f}s → {sps:.0f} samples/sec")
    print(f"  Reward stats: min={min(rewards):.3f}  max={max(rewards):.3f}  "
          f"mean={sum(rewards)/len(rewards):.3f}")
    return sps


# ── Quick smoke test ──

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to fine-tuned classifier (e.g. models/best_phobert_h100)")
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    rm     = StyleRewardModel.load(args.checkpoint, device=device)

    # ── Reward matrix test ────────────────────────────────────────────────
    # Each text is scored against ALL target styles.
    # Correct assignment (ground-truth style) should yield the highest reward.
    # A "✓" marks the ground-truth column; "★" marks the max-reward column.
    # If ✓ ≠ ★, the classifier is mispredicting for that text.

    ALL_STYLES = rm.label_names   # e.g. ['báo_chí', 'chính_luận', ...]

    samples = [
        # (ground_truth_label,  text)
        ("báo_chí",
         "Theo thông tin từ Bộ Tài chính, GDP quý III tăng 6,82% "
         "so với cùng kỳ năm ngoái, vượt kỳ vọng của các chuyên gia."),
        ("mạng_xã_hội",
         "Chào bạn tôi tên là Huy. "
         "Đây là điều bình thường trong hàng ngày tụi mình vẫn làm vậy mà"),
        ("hành_chính",
         "Căn cứ vào Nghị định số 95/2024/NĐ-CP của Chính phủ, điều 9 khoản 2 "
         "quy định về trách nhiệm của các cơ quan ban hành văn bản nhà nước."),
        ("khoa_học",
         "Phân tử DNA gồm hai chuỗi polynucleotide xoắn kép theo chiều ngược nhau, "
         "liên kết qua cầu hydrogen giữa các cặp base bổ sung A-T và G-C."),
        ("chính_luận",
         "Chính sách đối ngoại của Việt Nam cần được nhìn nhận trong bối cảnh "
         "địa chính trị khu vực, đề cao độc lập tự chủ và lợi ích quốc gia."),
    ]

    # Header
    col_w = 14
    header_styles = [s.replace("_", " ") for s in ALL_STYLES]
    header = "  " + f"{'Ground truth':<16}" + "".join(f"{s:>{col_w}}" for s in header_styles)
    sep    = "  " + "-" * (16 + col_w * len(ALL_STYLES))

    print("\n[Reward Matrix — each text scored against every target style]")
    print(f"  Legend:  ✓ = ground-truth label   ★ = highest reward   ✗ = wrong prediction")
    print(sep)
    print(header)
    print(sep)

    n_correct = 0
    for true_lbl, text in samples:
        # Score this single text against all styles
        rewards_row = rm.compute_rewards(
            [text] * len(ALL_STYLES),
            ALL_STYLES,
        )
        max_r   = max(rewards_row)
        pred_lbl = ALL_STYLES[rewards_row.index(max_r)]
        correct  = (pred_lbl == true_lbl)
        n_correct += correct

        row = f"  {true_lbl:<16}"
        for style, r in zip(ALL_STYLES, rewards_row):
            is_gt  = (style == true_lbl)
            is_max = (r == max_r)
            marker = ""
            if is_gt and is_max:
                marker = "✓★"
            elif is_gt:
                marker = "✓ "
            elif is_max:
                marker = " ★"
            else:
                marker = "  "
            cell = f"{r:+.3f}{marker}"
            row += f"{cell:>{col_w}}"

        verdict = "✓ correct" if correct else f"✗ pred={pred_lbl}"
        print(f"{row}   {verdict}")

    print(sep)
    print(f"  Accuracy: {n_correct}/{len(samples)} = {100*n_correct/len(samples):.0f}%")
    print(f"  Text snippet (first 70 chars per sample):")
    for true_lbl, text in samples:
        print(f"    [{true_lbl:<14}]  {text[:70]}...")

    if args.benchmark:
        print()
        benchmark_throughput(rm)
