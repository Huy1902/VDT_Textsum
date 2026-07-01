"""
Composite reward function for GRPO fine-tuning of the Abstractor (Model 3).

Design notes:
- All component rewards are scaled into a known range BEFORE weighting, so no
  single component can silently dominate due to scale mismatch.
- Structure reward gives PARTIAL credit (not binary) to avoid zero-variance
  groups early in training, which would make the advantage calc (R-mu)/sigma
  blow up or become pure noise.
- Faithfulness uses ROUGE-1 F1 (not recall) against the plan, plus a length-
  ratio penalty, so the policy can't "win" faithfulness by padding the
  summary with copied plan text.
- Format penalties are clipped to a bounded negative range so they can't
  swamp the positive signal from style/structure/faithfulness.
- A curriculum scheduler lets you ramp weights over training steps
  (structure first, then style/faithfulness), which is the standard fix for
  reward-hacking-via-format-skipping early in RL.

This module is intentionally framework-agnostic (no TRL / Transformers
imports). All heavy objects (classifier, segmenter) are injected as callables.
"""

import re
import logging
import math
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Callable

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Tag stripping (single compiled regex — do NOT use repeated .replace() calls)
# ---------------------------------------------------------------------------

# Matches structural bracket tags like [Luận điểm], [Luận cứ], [Luận kết],
# [Tiêu điểm], [Bối cảnh], [Chi tiết], generic [anything], plus the summary
# and plan wrapper tags (including full plan block content).
_DEFAULT_TAG_REGEX = re.compile(
    r"\[.*?\]"           # bracket tags e.g. [Luận điểm]
    r"|</?summary>"      # <summary> and </summary>
    r"|<plan>.*?</plan>", # full <plan>...</plan> block
    re.DOTALL,
)


def make_strip_tags_fn(extra_pattern: Optional[str] = None) -> Callable[[str], str]:
    """
    Returns a compiled strip function.  Pass extra_pattern to extend the regex
    if your templates introduce additional structural tokens.
    """
    if extra_pattern:
        pattern = re.compile(
            _DEFAULT_TAG_REGEX.pattern + "|" + extra_pattern,
            re.DOTALL,
        )
    else:
        pattern = _DEFAULT_TAG_REGEX

    def _strip(text: str) -> str:
        return pattern.sub("", text).strip()

    return _strip


# Singleton default strip function (used when no custom one is supplied)
default_strip_tags_fn: Callable[[str], str] = make_strip_tags_fn()


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class RewardConfig:
    # Final weights (used once curriculum ramp-up is complete)
    w_structure: float = 0.25
    w_style: float = 0.30
    w_faithfulness: float = 0.30
    w_format: float = 0.15

    # Curriculum: at step 0, structure dominates; weights interpolate to the
    # values above by `curriculum_steps`. Set curriculum_steps=0 to disable.
    curriculum_steps: int = 500
    structure_warmup_weight: float = 0.70  # structure weight at step 0

    # Format penalty bounds (post-clip, before weighting)
    format_penalty_floor: float = -1.0

    # Faithfulness: penalize summaries that are >X% the length of the plan
    # (discourages "win faithfulness by copy-pasting the plan")
    max_compression_ratio: float = 0.6  # summary_len / plan_len should stay below this

    # Advantage normalization epsilon (prevents div-by-zero on degenerate groups)
    advantage_eps: float = 1e-4

    # Threshold below which sigma is considered near-zero and a warning is logged
    degenerate_sigma_threshold: float = 1e-6

    # Required tags, in order, per target structure. Keyed by structure name
    # so you can support multiple target formats.
    structure_tags: Dict[str, List[str]] = field(default_factory=lambda: {
        "default": ["[Luận điểm]", "[Luận cứ]", "[Luận kết]"],
        # journalism inverted-pyramid
        "inverted-pyramid": ["[Tiêu điểm]", "[Bối cảnh]", "[Chi tiết]"],
        # alias used by extractor output
        "premise-argument-conclusion": ["[Luận điểm]", "[Luận cứ]", "[Luận kết]"],
    })

    summary_wrapper_tags: tuple = ("<summary>", "</summary>")
    min_summary_words: int = 30
    repeated_ngram_n: int = 4
    repeated_ngram_max_ratio: float = 0.25  # max fraction of repeated 4-grams allowed


# ---------------------------------------------------------------------------
# Component reward functions
# ---------------------------------------------------------------------------

def reward_structure(text: str, structure_key: str, cfg: RewardConfig) -> float:
    """
    Partial-credit structure reward.
    1.0  = all required tags present, in the correct order, no duplicates.
    0.0  = none present.
    In between: weighted combination of (a) fraction of tags present and
    (b) whether the present tags appear in the correct relative order.
    """
    tags = cfg.structure_tags.get(structure_key, cfg.structure_tags["default"])
    positions = []
    present_count = 0
    for tag in tags:
        idx = text.find(tag)
        if idx != -1:
            present_count += 1
            positions.append(idx)
        else:
            positions.append(None)

    presence_score = present_count / len(tags)

    # Order score: fraction of present tags that appear in increasing index order
    present_positions = [p for p in positions if p is not None]
    if len(present_positions) <= 1:
        order_score = 1.0 if present_positions else 0.0
    else:
        correct_pairs = sum(
            1 for i in range(len(present_positions) - 1)
            if present_positions[i] < present_positions[i + 1]
        )
        order_score = correct_pairs / (len(present_positions) - 1)

    # No-duplicate penalty: tags appearing more than once get penalized
    dup_penalty = 0.0
    for tag in tags:
        count = text.count(tag)
        if count > 1:
            dup_penalty += 0.1 * (count - 1)
    dup_penalty = min(dup_penalty, presence_score)  # don't go negative

    score = 0.6 * presence_score + 0.4 * order_score - dup_penalty
    return float(np.clip(score, 0.0, 1.0))


def reward_style(
    text: str,
    target_style_idx: int,
    style_classifier_fn: Callable[[str], np.ndarray],
    strip_tags_fn: Callable[[str], str],
) -> float:
    """
    style_classifier_fn: takes clean text, returns softmax probs over style classes.
    strip_tags_fn: removes structural tags before classification (classifier
    was presumably not trained on bracketed tag tokens).
    Already bounded [0, 1] since it's a softmax probability — no clipping needed.
    """
    clean_text = strip_tags_fn(text)
    if not clean_text.strip():
        return 0.0
    probs = style_classifier_fn(clean_text)
    return float(probs[target_style_idx])


def _word_ngrams(words: List[str], n: int) -> List[tuple]:
    return [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]


def reward_faithfulness(
    summary_text: str,
    plan_text: str,
    cfg: RewardConfig,
    segment_fn: Optional[Callable[[str], str]] = None,
) -> float:
    """
    ROUGE-1 F1 between summary and plan, with a compression-ratio penalty so
    the model can't game faithfulness by copying large chunks of the plan
    verbatim.

    Vietnamese-aware: if `segment_fn` is provided, it is called on both texts
    to tokenize into proper words (not syllables) before computing overlap.
    The segment_fn should take raw text and return a space-joined segmented
    string (e.g. "công_nghệ thông_tin" → pass as-is or pre-joined).

    Callers should pre-segment plan_text once per prompt and reuse it across
    all G completions (see grpo_reward_adapter.py plan caching).
    """
    if segment_fn is not None:
        summary_text = segment_fn(summary_text)
        plan_text = segment_fn(plan_text)

    summary_words = summary_text.split()
    plan_words = plan_text.split()
    if not summary_words or not plan_words:
        return 0.0

    summary_set = set(summary_words)
    plan_set = set(plan_words)
    overlap = len(summary_set & plan_set)

    precision = overlap / len(summary_set) if summary_set else 0.0
    recall = overlap / len(plan_set) if plan_set else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    # Compression penalty: discourage dumping plan content wholesale
    compression_ratio = len(summary_words) / max(len(plan_words), 1)
    if compression_ratio > cfg.max_compression_ratio:
        overflow = compression_ratio - cfg.max_compression_ratio
        penalty = min(overflow, 0.5)  # cap penalty magnitude
        f1 = max(0.0, f1 - penalty)

    return float(np.clip(f1, 0.0, 1.0))


def reward_format(text: str, cfg: RewardConfig) -> float:
    """
    Returns a value in [format_penalty_floor, 0.0]. Penalties accumulate but
    are clipped at the floor so a single bad completion can't dominate
    R_total and destabilize the group's advantage calc.
    """
    penalty = 0.0
    open_tag, close_tag = cfg.summary_wrapper_tags

    if open_tag not in text or close_tag not in text:
        penalty -= 0.4

    inner = text
    if open_tag in text and close_tag in text:
        try:
            inner = text.split(open_tag, 1)[1].split(close_tag, 1)[0]
        except IndexError:
            inner = text

    word_count = len(inner.split())
    if word_count < cfg.min_summary_words:
        deficit_ratio = (cfg.min_summary_words - word_count) / cfg.min_summary_words
        penalty -= 0.3 * deficit_ratio

    # Repeated n-gram penalty (degenerate looping is a classic RL reward hack)
    words = inner.split()
    n = cfg.repeated_ngram_n
    if len(words) >= n:
        ngrams = _word_ngrams(words, n)
        if ngrams:
            unique_ratio = len(set(ngrams)) / len(ngrams)
            repeated_ratio = 1.0 - unique_ratio
            if repeated_ratio > cfg.repeated_ngram_max_ratio:
                penalty -= 0.3 * (repeated_ratio - cfg.repeated_ngram_max_ratio)

    return float(np.clip(penalty, cfg.format_penalty_floor, 0.0))


# ---------------------------------------------------------------------------
# Curriculum-weighted combination
# ---------------------------------------------------------------------------

def get_curriculum_weights(step: int, cfg: RewardConfig) -> Dict[str, float]:
    """
    Linearly ramps structure weight down from `structure_warmup_weight` to
    `w_structure`, redistributing the freed weight proportionally to
    style/faithfulness/format's final-target ratios. Disabled (returns final
    weights immediately) if curriculum_steps <= 0.
    """
    if cfg.curriculum_steps <= 0:
        return dict(structure=cfg.w_structure, style=cfg.w_style,
                     faithfulness=cfg.w_faithfulness, format=cfg.w_format)

    t = min(step / cfg.curriculum_steps, 1.0)
    structure_w = cfg.structure_warmup_weight + t * (cfg.w_structure - cfg.structure_warmup_weight)

    remaining = 1.0 - structure_w
    final_other_total = cfg.w_style + cfg.w_faithfulness + cfg.w_format
    style_w = remaining * (cfg.w_style / final_other_total)
    faith_w = remaining * (cfg.w_faithfulness / final_other_total)
    format_w = remaining * (cfg.w_format / final_other_total)

    return dict(structure=structure_w, style=style_w, faithfulness=faith_w, format=format_w)


def compute_total_reward(
    text: str,
    plan_text: str,
    structure_key: str,
    target_style_idx: int,
    style_classifier_fn: Callable[[str], np.ndarray],
    strip_tags_fn: Callable[[str], str],
    cfg: RewardConfig,
    step: int = 0,
    segment_fn: Optional[Callable[[str], str]] = None,
) -> Dict[str, float]:
    """
    Returns a dict with each component score AND the weighted total, so you
    can log component-wise rewards to wandb/tensorboard separately — this is
    essential for diagnosing which reward is being hacked or stalled.

    Args:
        text:               Raw completion text from the model.
        plan_text:          Pre-segmented plan text (if segment_fn=None) or
                            raw plan text (if segment_fn is provided).
        structure_key:      Key into cfg.structure_tags.
        target_style_idx:   Class index for the target writing style.
        style_classifier_fn: Callable(clean_text) -> softmax probs array.
        strip_tags_fn:      Callable(text) -> text with structural tags removed.
        cfg:                RewardConfig instance.
        step:               Current training step (for curriculum scheduling).
        segment_fn:         Optional Vietnamese word segmenter: (text) -> str.
                            Applied to summary+plan before faithfulness scoring.
    """
    r_structure = reward_structure(text, structure_key, cfg)
    r_style = reward_style(text, target_style_idx, style_classifier_fn, strip_tags_fn)
    # Strip structural tags from summary before faithfulness (don't penalise
    # tags as "words" in the overlap — classifier was trained on clean prose)
    r_faith = reward_faithfulness(strip_tags_fn(text), plan_text, cfg, segment_fn=segment_fn)
    r_format = reward_format(text, cfg)

    weights = get_curriculum_weights(step, cfg)

    r_total = (
        weights["structure"] * r_structure
        + weights["style"] * r_style
        + weights["faithfulness"] * r_faith
        + weights["format"] * r_format
    )

    return {
        "r_structure": r_structure,
        "r_style": r_style,
        "r_faithfulness": r_faith,
        "r_format": r_format,
        "weights": weights,
        "r_total": r_total,
    }


# ---------------------------------------------------------------------------
# Group advantage normalization (GRPO core step)
# ---------------------------------------------------------------------------

def compute_group_advantages(rewards: List[float], cfg: RewardConfig) -> np.ndarray:
    """
    A = (R - mu) / (sigma + eps)
    The epsilon guards against the degenerate case where every completion in
    the group scored identically (common early in training when, e.g., all G
    completions fail structure the same way) — without it, sigma=0 produces
    NaN/inf advantages and corrupts the policy gradient.

    Emits a WARNING log when sigma < cfg.degenerate_sigma_threshold (near-zero
    variance). Track frequency per epoch — if it's frequent, the structure
    curriculum warmup may not be long enough (all completions are scoring
    identically, so there's no gradient signal from this group).
    """
    r = np.array(rewards, dtype=np.float64)
    mu = r.mean()
    sigma = r.std()

    if sigma < cfg.degenerate_sigma_threshold:
        logger.warning(
            "Degenerate group detected: sigma=%.2e < threshold %.2e "
            "(all %d completions scored ~%.4f). "
            "No gradient signal from this group. "
            "If frequent, consider extending curriculum_steps.",
            sigma, cfg.degenerate_sigma_threshold, len(rewards), mu,
        )

    return (r - mu) / (sigma + cfg.advantage_eps)