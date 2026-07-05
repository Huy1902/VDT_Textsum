
import re
import logging
import math
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Callable

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Tag stripping
# ---------------------------------------------------------------------------

_DEFAULT_TAG_REGEX = re.compile(
    r"\[.*?\]"
    r"|</?summary>"
    r"|<plan>.*?</plan>",
    re.DOTALL,
)


def make_strip_tags_fn(extra_pattern: Optional[str] = None) -> Callable[[str], str]:
    """Returns a strip function. Pass extra_pattern to extend the default regex."""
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


default_strip_tags_fn: Callable[[str], str] = make_strip_tags_fn()


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class RewardConfig:
    w_structure: float = 0.25
    w_style: float = 0.30
    w_faithfulness: float = 0.30
    w_format: float = 0.15

    # Curriculum: ramp from structure-heavy to final weights over N steps. 0 = disabled.
    curriculum_steps: int = 500
    structure_warmup_weight: float = 0.70

    format_penalty_floor: float = -1.0

    # Penalize if summary_len / plan_len exceeds this (prevents copy-paste gaming)
    max_compression_ratio: float = 0.6

    advantage_eps: float = 1e-4

    degenerate_sigma_threshold: float = 1e-6

    structure_tags: Dict[str, List[str]] = field(default_factory=lambda: {
        "default": ["[Luận điểm]", "[Luận cứ]", "[Luận kết]"],
        "inverted-pyramid": ["[Tiêu điểm]", "[Bối cảnh]", "[Chi tiết]"],
        "premise-argument-conclusion": ["[Luận điểm]", "[Luận cứ]", "[Luận kết]"],
    })

    summary_wrapper_tags: tuple = ("<summary>", "</summary>")
    min_summary_words: int = 30
    repeated_ngram_n: int = 4
    repeated_ngram_max_ratio: float = 0.25


# ---------------------------------------------------------------------------
# Component reward functions
# ---------------------------------------------------------------------------

def reward_structure(text: str, structure_key: str, cfg: RewardConfig) -> float:
    """Partial-credit structure reward: presence × order − duplicate penalty. Range [0, 1]."""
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

    # Order: fraction of adjacent present-tag pairs in correct position
    present_positions = [p for p in positions if p is not None]
    if len(present_positions) <= 1:
        order_score = 1.0 if present_positions else 0.0
    else:
        correct_pairs = sum(
            1 for i in range(len(present_positions) - 1)
            if present_positions[i] < present_positions[i + 1]
        )
        order_score = correct_pairs / (len(present_positions) - 1)

    dup_penalty = 0.0
    for tag in tags:
        count = text.count(tag)
        if count > 1:
            dup_penalty += 0.1 * (count - 1)
    dup_penalty = min(dup_penalty, presence_score)

    score = 0.6 * presence_score + 0.4 * order_score - dup_penalty
    return float(np.clip(score, 0.0, 1.0))


def reward_style(
    text: str,
    target_style_idx: int,
    style_classifier_fn: Callable[[str], np.ndarray],
    strip_tags_fn: Callable[[str], str],
) -> float:
    """Softmax probability for the target style class. Tags stripped first."""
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
    """ROUGE-1 F1 vs plan with compression-ratio penalty. Uses segment_fn for Vietnamese word boundaries if provided."""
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

    # Penalize overlong summaries (anti-copy-paste)
    compression_ratio = len(summary_words) / max(len(plan_words), 1)
    if compression_ratio > cfg.max_compression_ratio:
        overflow = compression_ratio - cfg.max_compression_ratio
        penalty = min(overflow, 0.5)
        f1 = max(0.0, f1 - penalty)

    return float(np.clip(f1, 0.0, 1.0))


def reward_format(text: str, cfg: RewardConfig) -> float:
    """Format penalty in [format_penalty_floor, 0.0]. Checks wrapper tags, min length, n-gram loops."""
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

    # Repeated n-gram penalty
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
    """Linear ramp from structure-heavy to final weights over curriculum_steps."""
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
    """Compute all component rewards and curriculum-weighted total. Returns dict for per-component logging."""
    r_structure = reward_structure(text, structure_key, cfg)
    r_style = reward_style(text, target_style_idx, style_classifier_fn, strip_tags_fn)
    # Strip tags before faithfulness (tags shouldn't count as word overlap)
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
    """A = (R - mu) / (sigma + eps). Warns on near-zero variance groups."""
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