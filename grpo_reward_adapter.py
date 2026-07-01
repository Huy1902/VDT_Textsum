"""
TRL-specific glue code wiring reward_function.py into GRPOTrainer.

Checked against TRL 1.5.1 (installed in textsum conda env).

TRL 1.5.1 reward_funcs calling convention (verified via _calculate_rewards source):
  - Signature: fn(prompts, completions, completion_ids, **kwargs)
  - `prompts`      : List of prompt messages (list-of-dicts for conversational mode)
  - `completions`  : List of completion messages (list-of-dicts for conversational)
  - `completion_ids`: List[List[int]] — token IDs of the completions
  - `**kwargs`     : Contains ALL extra dataset columns (style, target_structure,
                     plan, etc.) plus injected special keys:
                       - trainer_state  : TrainerState object with .global_step
                       - log_extra      : callback to log extra columns to completions table
                       - log_metric     : callback to log additional scalar metrics
  - Return         : List[float] of length len(completions)

This module is the ONLY file that imports from trl/transformers. reward_function.py
stays framework-agnostic.
"""

from __future__ import annotations

import re
import logging
import warnings
from typing import List, Optional, Any

import numpy as np
import torch
import wandb

from reward_function import (
    RewardConfig,
    compute_total_reward,
    compute_group_advantages,
    get_curriculum_weights,
    default_strip_tags_fn,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Style label → class index mapping
# (Keep in sync with the classifier training label order in finetune_classifier.py)
# ---------------------------------------------------------------------------
STYLE_TO_ID: dict[str, int] = {
    "báo chí": 0,
    "báo_chí": 0,
    "chính luận": 1,
    "chính_luận": 1,
    "khoa học": 2,
    "khoa_học": 2,
    "hành chính": 3,
    "hành_chính": 3,
    "sinh hoạt": 4,
    "sinh_hoạt": 4,
    "mạng xã hội": 4,   # alias → same class as sinh hoạt
    "mạng_xã_hội": 4,
}

NUM_STYLE_CLASSES = 5   # must match classifier head output dim


# ---------------------------------------------------------------------------
# Vietnamese word segmenter (underthesea)
# Loaded once per process at adapter construction time, NOT per call.
# ---------------------------------------------------------------------------

def _build_segment_fn():
    """
    Returns a callable (raw_text) -> segmented_str using underthesea.
    `underthesea` is listed in requirements_sft.txt and confirmed installed.

    Vietnamese is syllable-spaced ("công nghệ thông tin" = 4 syllable-tokens
    but 2 words). Naive .split() overlap UNDERCOUNTS faithfulness by treating
    multi-syllable words as separate unigrams. word_tokenize() groups them
    correctly ("công_nghệ", "thông_tin").
    """
    try:
        from underthesea import word_tokenize as _wt

        def _segment(text: str) -> str:
            try:
                return " ".join(_wt(text))
            except Exception as exc:
                logger.warning("underthesea segmentation failed (%s); falling back to raw text.", exc)
                return text

        logger.info("Vietnamese word segmenter: underthesea loaded successfully.")
        return _segment

    except ImportError:
        warnings.warn(
            "underthesea not found. Vietnamese word segmentation will be skipped "
            "(faithfulness reward uses naive syllable split). "
            "Install with: pip install underthesea",
            ImportWarning,
            stacklevel=2,
        )
        return None  # caller must handle None gracefully


# ---------------------------------------------------------------------------
# Style classifier wrapper
# ---------------------------------------------------------------------------

def build_style_classifier_fn(
    classifier_path: str,
    device: str = "cuda",
    max_length: int = 256,
):
    """
    Load PhoBERT/XLM-R classifier once and return a batch-classify callable.

    The returned function takes a List[str] of clean texts and returns a
    List[np.ndarray] of softmax probability arrays.

    Kept separate from the per-completion reward_style call so we can do a
    single forward pass over the entire (batch_size × num_generations) batch
    rather than one forward per completion.

    Device note: load on a DEDICATED device string (e.g. "cuda:1" if you have
    multiple GPUs, or "cpu" on single-GPU setups) to avoid VRAM contention
    with the policy model which lives on "cuda:0".
    """
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    logger.info("Loading style classifier from %s on %s ...", classifier_path, device)
    clf_tok = AutoTokenizer.from_pretrained(classifier_path)
    clf_model = AutoModelForSequenceClassification.from_pretrained(
        classifier_path,
        torch_dtype=torch.float16,
        ignore_mismatched_sizes=True,
    ).to(device)
    clf_model.eval()
    logger.info("Style classifier loaded (%.1f M params).",
                sum(p.numel() for p in clf_model.parameters()) / 1e6)

    def _batch_classify(texts: List[str]) -> List[np.ndarray]:
        """
        texts: list of clean (tag-stripped) strings.
        Returns: list of np.ndarray of shape (num_classes,) with softmax probs.
        """
        if not texts:
            return []
        enc = clf_tok(
            texts,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
            padding=True,
        ).to(device)
        with torch.inference_mode():
            logits = clf_model(**enc).logits          # (B, num_classes)
            probs = torch.softmax(logits, dim=-1).cpu().numpy()  # (B, num_classes)
        return [probs[i] for i in range(len(probs))]

    return _batch_classify


# ---------------------------------------------------------------------------
# Completion content extractor
# ---------------------------------------------------------------------------

def _extract_text(completion: Any) -> str:
    """
    TRL 1.5.1 in conversational mode passes completions as list-of-dicts
    [{"role": "assistant", "content": "..."}].  In non-conversational mode
    it's a plain string.  Handle both.
    """
    if isinstance(completion, list):
        for msg in reversed(completion):
            if isinstance(msg, dict) and msg.get("role") == "assistant":
                return msg.get("content", "")
        # fallback: concatenate all content
        return " ".join(m.get("content", "") for m in completion if isinstance(m, dict))
    return str(completion)


# ---------------------------------------------------------------------------
# Main reward adapter class
# ---------------------------------------------------------------------------

class GRPORewardAdapter:
    """
    Wraps all reward components into a single callable conforming to TRL 1.5.1
    reward_funcs interface:
        fn(prompts, completions, completion_ids, **kwargs) -> List[float]

    Usage in train_grpo.py:
        adapter = GRPORewardAdapter(...)
        trainer = GRPOTrainer(..., reward_funcs=[adapter.get_rewards])
    """

    def __init__(
        self,
        classifier_path: str,
        cfg: Optional[RewardConfig] = None,
        classifier_device: str = "cpu",
        log_to_wandb: bool = True,
    ):
        self.cfg = cfg or RewardConfig()
        self.log_to_wandb = log_to_wandb

        # --- Build helpers (loaded ONCE here, never per-call) ---
        self._batch_classify = build_style_classifier_fn(
            classifier_path, device=classifier_device
        )
        self._segment_fn = _build_segment_fn()
        self._strip_fn = default_strip_tags_fn

        # Degenerate-group tracking across the training run
        self._degenerate_group_count = 0
        self._total_group_count = 0

    # ------------------------------------------------------------------ #
    #  TRL reward function interface                                       #
    # ------------------------------------------------------------------ #

    def get_rewards(
        self,
        prompts: List[Any],
        completions: List[Any],
        completion_ids: Optional[List[List[int]]] = None,
        **kwargs,
    ) -> List[float]:
        """
        Called once per micro-batch by TRL's _calculate_rewards.

        kwargs populated by TRL 1.5.1 (verified from source):
          - trainer_state  : transformers.TrainerState → .global_step
          - log_extra      : callable for extra completion columns
          - log_metric     : callable for scalar metrics
          - <any dataset column not named 'prompt'/'completion'/'completion_ids'>
              → style, target_structure, plan (list of values, one per completion)
        """
        # ── 1. Current training step (for curriculum weights) ──────────
        trainer_state = kwargs.get("trainer_state", None)
        step = trainer_state.global_step if trainer_state is not None else 0

        # ── 2. Extract text from TRL completion objects ─────────────────
        texts = [_extract_text(c) for c in completions]
        n = len(texts)

        # ── 3. Retrieve per-example metadata from dataset kwargs ────────
        # TRL passes dataset columns as lists aligned with completions.
        styles = self._coerce_list(kwargs.get("style", []), n, default="báo chí")
        structures = self._coerce_list(kwargs.get("target_structure", []), n, default="default")
        plans = self._coerce_list(kwargs.get("plan", []), n, default="")

        # ── 4. Strip tags for style classification ──────────────────────
        stripped_texts = [self._strip_fn(t) for t in texts]

        # ── 5. Batch classify (single forward pass) ─────────────────────
        non_empty_mask = [bool(t.strip()) for t in stripped_texts]
        non_empty_texts = [t for t, m in zip(stripped_texts, non_empty_mask) if m]

        if non_empty_texts:
            probs_non_empty = self._batch_classify(non_empty_texts)
        else:
            probs_non_empty = []

        probs_list: List[np.ndarray] = []
        it = iter(probs_non_empty)
        for is_valid in non_empty_mask:
            if is_valid:
                probs_list.append(next(it))
            else:
                probs_list.append(np.zeros(NUM_STYLE_CLASSES, dtype=np.float32))

        # ── 6. Segment unique plans once (cache per-prompt) ─────────────
        plan_seg_cache: dict[str, str] = {}
        for plan_raw in set(plans):
            if plan_raw:
                plan_seg_cache[plan_raw] = self._segment_text(plan_raw)

        # ── 7. Compute per-completion rewards ───────────────────────────
        total_rewards: List[float] = []
        comp_lists: dict[str, List[float]] = {
            "r_structure": [], "r_style": [],
            "r_faithfulness": [], "r_format": [], "r_total": [],
        }

        for i in range(n):
            style_str = styles[i].lower() if i < len(styles) else "báo chí"
            style_idx = STYLE_TO_ID.get(style_str, 0)
            structure_key = structures[i] if i < len(structures) else "default"
            plan_raw = plans[i] if i < len(plans) else ""
            seg_plan = plan_seg_cache.get(plan_raw, "")

            # Inject static probs as a closure so reward_style doesn't need
            # to call the classifier again (we already ran a batch pass above).
            captured_probs = probs_list[i]

            def _static_classify(_text: str, _probs=captured_probs) -> np.ndarray:
                return _probs

            result = compute_total_reward(
                text=texts[i],
                plan_text=seg_plan,
                structure_key=structure_key,
                target_style_idx=style_idx,
                style_classifier_fn=_static_classify,
                strip_tags_fn=self._strip_fn,
                cfg=self.cfg,
                step=step,
                # segment_fn=None because we pre-segment plan above and the
                # summary (strip_tags_fn(texts[i])) is segmented inline below
                segment_fn=None,
            )

            # Override faithfulness with properly Vietnamese-segmented texts
            # (we can't pass segment_fn into compute_total_reward here because
            # structure/format checks need the original unsegmented text)
            if self._segment_fn is not None:
                seg_summary = self._segment_text(self._strip_fn(texts[i]))
                from reward_function import reward_faithfulness
                r_faith_seg = reward_faithfulness(seg_summary, seg_plan, self.cfg, segment_fn=None)
                weights = get_curriculum_weights(step, self.cfg)
                # Patch faithfulness in result dict and recompute total
                result["r_faithfulness"] = r_faith_seg
                result["r_total"] = (
                    weights["structure"] * result["r_structure"]
                    + weights["style"] * result["r_style"]
                    + weights["faithfulness"] * result["r_faithfulness"]
                    + weights["format"] * result["r_format"]
                )

            total_rewards.append(result["r_total"])
            for k in comp_lists:
                comp_lists[k].append(result[k])

        # ── 8. Degenerate-group detection ────────────────────────────────
        # TRL calls this function once per micro-batch (all num_gen completions
        # for all prompts in the batch, flattened). We reconstruct groups.
        num_generations = kwargs.get("num_generations", None)
        if num_generations is None:
            # Infer from the ratio — TRL always generates equal G per prompt
            num_prompts = len(prompts)
            if num_prompts > 0 and n % num_prompts == 0:
                num_generations = n // num_prompts
        if num_generations and num_generations > 1:
            for g_start in range(0, n, num_generations):
                group = total_rewards[g_start: g_start + num_generations]
                if len(group) == num_generations:
                    self._total_group_count += 1
                    sigma = float(np.std(group))
                    if sigma < self.cfg.degenerate_sigma_threshold:
                        self._degenerate_group_count += 1

        # ── 9. W&B logging ───────────────────────────────────────────────
        if self.log_to_wandb and wandb.run is not None:
            self._log_wandb(comp_lists, step)

        return total_rewards

    # ------------------------------------------------------------------ #
    #  Helpers                                                             #
    # ------------------------------------------------------------------ #

    def _segment_text(self, text: str) -> str:
        if self._segment_fn is not None and text.strip():
            return self._segment_fn(text)
        return text

    @staticmethod
    def _coerce_list(value: Any, n: int, default: Any) -> List[Any]:
        """Ensure a value is a list of length n; broadcast scalars."""
        if isinstance(value, (str, int, float)):
            return [value] * n
        if isinstance(value, list):
            if len(value) == n:
                return value
            if len(value) == 0:
                return [default] * n
        return [default] * n

    def _log_wandb(self, comp_lists: dict, step: int) -> None:
        weights = get_curriculum_weights(step, self.cfg)
        log_dict: dict = {}

        for k, v_list in comp_lists.items():
            if v_list:
                log_dict[f"rewards/mean_{k}"] = float(np.mean(v_list))
                log_dict[f"rewards/hist_{k}"] = wandb.Histogram(v_list)

        for wk, wv in weights.items():
            log_dict[f"curriculum/w_{wk}"] = wv

        # Degenerate group rate
        if self._total_group_count > 0:
            log_dict["rewards/degenerate_group_rate"] = (
                self._degenerate_group_count / self._total_group_count
            )

        wandb.log(log_dict, step=step, commit=False)


# ---------------------------------------------------------------------------
# Convenience: StepCounterCallback (fallback if trainer_state unavailable)
# ---------------------------------------------------------------------------

from transformers import TrainerCallback

class StepCounterCallback(TrainerCallback):
    """
    A minimal TrainerCallback that exposes the current global_step via a
    shared mutable counter.  Used as a fallback ONLY if TRL stops injecting
    trainer_state into reward_kwargs (API change risk).

    Usage:
        counter = StepCounterCallback()
        trainer = GRPOTrainer(..., callbacks=[counter])
        # Then read counter.step inside reward functions
    """

    def __init__(self):
        self.step: int = 0

    def on_step_end(self, args, state, control, **kwargs):
        self.step = state.global_step
