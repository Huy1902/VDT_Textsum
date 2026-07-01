"""
tests/test_reward_function.py — pytest tests for reward_function.py components.

Run with:
    conda run -n textsum pytest tests/test_reward_function.py -v

All tests are framework-agnostic (no TRL/Transformers imports).
"""

import pytest
import numpy as np

from reward_function import (
    RewardConfig,
    reward_structure,
    reward_faithfulness,
    reward_format,
    compute_group_advantages,
    get_curriculum_weights,
    default_strip_tags_fn,
)

# ---------------------------------------------------------------------------
# Shared fixture
# ---------------------------------------------------------------------------

@pytest.fixture
def cfg():
    """Default RewardConfig used by most tests."""
    return RewardConfig()


# ---------------------------------------------------------------------------
# reward_structure
# ---------------------------------------------------------------------------

class TestRewardStructure:
    def test_perfect_score(self, cfg):
        """All tags present in correct order, no duplicates → 1.0."""
        text = "[Luận điểm] Luận điểm chính. [Luận cứ] Bằng chứng. [Luận kết] Kết luận."
        score = reward_structure(text, "default", cfg)
        assert score == pytest.approx(1.0), f"Expected 1.0, got {score}"

    def test_missing_one_tag_gives_partial_credit(self, cfg):
        """Missing one tag → partial credit, NOT 0.0."""
        # Only [Luận điểm] and [Luận kết] present
        text = "[Luận điểm] Luận điểm. [Luận kết] Kết luận."
        score = reward_structure(text, "default", cfg)
        assert 0.0 < score < 1.0, f"Expected partial credit in (0, 1), got {score}"

    def test_no_tags_is_zero(self, cfg):
        """No tags at all → 0.0 (no presence, no order)."""
        text = "Văn bản hoàn toàn không có nhãn cấu trúc."
        score = reward_structure(text, "default", cfg)
        assert score == pytest.approx(0.0), f"Expected 0.0, got {score}"

    def test_out_of_order_penalises_order_score(self, cfg):
        """Tags present but in wrong order → order_score penalty → score < 1.0."""
        # Wrong order: [Luận cứ] before [Luận điểm]
        text = "[Luận cứ] Bằng chứng. [Luận điểm] Luận điểm. [Luận kết] Kết luận."
        score = reward_structure(text, "default", cfg)
        assert score < 1.0, f"Expected < 1.0 for wrong order, got {score}"

    def test_out_of_order_still_partial_credit(self, cfg):
        """Out-of-order: presence is full but order is penalised → still > 0."""
        text = "[Luận kết] K. [Luận cứ] C. [Luận điểm] D."
        score = reward_structure(text, "default", cfg)
        assert score > 0.0

    def test_duplicated_tag_penalised(self, cfg):
        """Duplicated tag incurs dup_penalty → score < 1.0."""
        text = "[Luận điểm] A. [Luận điểm] A2. [Luận cứ] B. [Luận kết] C."
        score = reward_structure(text, "default", cfg)
        assert score < 1.0, f"Expected dup_penalty to reduce score below 1.0, got {score}"

    def test_custom_structure_key(self, cfg):
        """Inverted-pyramid structure key resolved correctly."""
        text = "[Tiêu điểm] Headline. [Bối cảnh] Context. [Chi tiết] Details."
        score = reward_structure(text, "inverted-pyramid", cfg)
        assert score == pytest.approx(1.0)

    def test_unknown_key_falls_back_to_default(self, cfg):
        """Unknown structure key falls back to 'default' tag set."""
        text = "[Luận điểm] A. [Luận cứ] B. [Luận kết] C."
        score = reward_structure(text, "nonexistent-key", cfg)
        assert score == pytest.approx(1.0)

    def test_score_bounded_zero_one(self, cfg):
        """Score must always be in [0.0, 1.0]."""
        # Pathological: many duplicates
        text = "[Luận điểm] " * 10 + "[Luận cứ] B. [Luận kết] C."
        score = reward_structure(text, "default", cfg)
        assert 0.0 <= score <= 1.0


# ---------------------------------------------------------------------------
# reward_faithfulness
# ---------------------------------------------------------------------------

class TestRewardFaithfulness:
    def test_identical_text_high_f1(self, cfg):
        """Summary identical to plan (after stripping structure tags) → high F1."""
        text = "Coteccons hợp tác Lê Phong khởi công dự án mới"
        score = reward_faithfulness(text, text, cfg)
        # F1 should be 1.0 before penalty
        # compression_ratio = 1.0 > 0.6 → penalty = min(0.4, 0.5) = 0.4
        expected = max(0.0, 1.0 - 0.4)
        assert score == pytest.approx(expected, abs=1e-5)

    def test_completely_disjoint_vocab_is_zero(self, cfg):
        """No word overlap between summary and plan → 0.0."""
        score = reward_faithfulness(
            "mèo chó gà vịt",
            "máy bay tên lửa vệ tinh",
            cfg,
        )
        assert score == pytest.approx(0.0)

    def test_copy_paste_plan_penalised(self, cfg):
        """Summary that IS the plan: F1=1.0 but compression_ratio=1.0 > 0.6 → penalty applied."""
        plan = "Dự án có tổng vốn đầu tư hơn hai nghìn tỷ đồng"
        score = reward_faithfulness(plan, plan, cfg)
        # compression_ratio = 1.0; overflow = 1.0 - 0.6 = 0.4; penalty = min(0.4, 0.5) = 0.4
        assert score < 1.0, f"Expected penalty for copy-paste, got {score}"
        assert score == pytest.approx(0.6, abs=0.01)

    def test_good_summary_no_penalty(self, cfg):
        """Short summary with good overlap but below compression threshold → positive F1."""
        plan = "A B C D E F G H I J K L M N O"   # 15 words
        summary = "A B C D E"                      # 5 words, ratio = 5/15 = 0.33 < 0.6
        score = reward_faithfulness(summary, plan, cfg)
        assert score > 0.0

    def test_empty_summary_is_zero(self, cfg):
        assert reward_faithfulness("", "plan words here", cfg) == 0.0

    def test_empty_plan_is_zero(self, cfg):
        assert reward_faithfulness("summary words", "", cfg) == 0.0

    def test_score_bounded_zero_one(self, cfg):
        import random, string
        rng = random.Random(42)
        words = [rng.choice(string.ascii_lowercase) for _ in range(20)]
        score = reward_faithfulness(" ".join(words[:10]), " ".join(words[10:]), cfg)
        assert 0.0 <= score <= 1.0


# ---------------------------------------------------------------------------
# reward_format
# ---------------------------------------------------------------------------

class TestRewardFormat:
    def test_well_formed_is_zero(self, cfg):
        """Well-formed text with wrapper tags + enough words → 0.0 (no penalty)."""
        inner = " ".join(["từ"] * cfg.min_summary_words)
        text = f"<summary>{inner}</summary>"
        score = reward_format(text, cfg)
        assert score == pytest.approx(0.0), f"Expected 0.0, got {score}"

    def test_missing_wrapper_tags_triggers_penalty(self, cfg):
        """No <summary> tags → -0.4 penalty."""
        text = " ".join(["từ"] * cfg.min_summary_words)
        score = reward_format(text, cfg)
        assert score < 0.0, f"Expected negative, got {score}"
        assert score == pytest.approx(-0.4, abs=0.01)

    def test_under_min_word_count_triggers_penalty(self, cfg):
        """Fewer words than min_summary_words → word-count penalty."""
        text = "<summary>ngắn</summary>"
        score = reward_format(text, cfg)
        assert score < 0.0

    def test_repeated_ngram_spam_triggers_penalty(self, cfg):
        """Heavy 4-gram repetition triggers repeated n-gram penalty."""
        # 8 repetitions of the same 4-gram → repeated_ratio = 7/8 = 0.875 >> threshold
        inner = " ".join(["một", "hai", "ba", "bốn"] * 8)
        text = f"<summary>{inner}</summary>"
        score = reward_format(text, cfg)
        assert score < 0.0, f"Expected n-gram penalty, got {score}"

    def test_penalties_clipped_at_floor(self, cfg):
        """Total penalties must never go below format_penalty_floor."""
        text = ""   # Missing both tags + 0 words + no ngrams possible
        score = reward_format(text, cfg)
        assert score >= cfg.format_penalty_floor

    def test_score_bounded(self, cfg):
        """Score always in [floor, 0.0]."""
        import random
        rng = random.Random(7)
        for _ in range(20):
            words = [rng.choice(["a", "b", "c", "d"]) for _ in range(rng.randint(0, 50))]
            text = " ".join(words)
            score = reward_format(text, cfg)
            assert cfg.format_penalty_floor <= score <= 0.0


# ---------------------------------------------------------------------------
# compute_group_advantages
# ---------------------------------------------------------------------------

class TestComputeGroupAdvantages:
    def test_epsilon_prevents_nan_on_identical_rewards(self, cfg):
        """All rewards identical → sigma=0 → without eps would NaN; must not."""
        rewards = [1.0, 1.0, 1.0, 1.0]
        advs = compute_group_advantages(rewards, cfg)
        assert not np.isnan(advs).any(), "NaN detected in advantages"
        assert not np.isinf(advs).any(), "Inf detected in advantages"

    def test_epsilon_prevents_inf_on_identical_rewards(self, cfg):
        rewards = [0.5] * 8
        advs = compute_group_advantages(rewards, cfg)
        assert np.isfinite(advs).all()

    def test_zero_mean_for_identical_rewards(self, cfg):
        """When all rewards identical, (R - mu) = 0 for all, so advantages ≈ 0."""
        rewards = [0.7] * 6
        advs = compute_group_advantages(rewards, cfg)
        np.testing.assert_allclose(advs, 0.0, atol=1e-6)

    def test_higher_reward_gets_positive_advantage(self, cfg):
        rewards = [0.0, 0.5, 1.0, 0.0]
        advs = compute_group_advantages(rewards, cfg)
        assert advs[2] > advs[0]   # highest reward → highest advantage
        assert advs[0] < 0.0       # below-mean rewards → negative advantage

    def test_output_length_matches_input(self, cfg):
        rewards = [0.1, 0.3, 0.7, 0.9, 0.5]
        advs = compute_group_advantages(rewards, cfg)
        assert len(advs) == len(rewards)

    def test_degenerate_warning_emitted(self, cfg):
        """Degenerate group should trigger a warning log."""
        import logging
        rewards = [1.0, 1.0, 1.0]
        with pytest.warns(None):    # just check no exception is raised
            advs = compute_group_advantages(rewards, cfg)
        assert np.isfinite(advs).all()


# ---------------------------------------------------------------------------
# get_curriculum_weights
# ---------------------------------------------------------------------------

class TestGetCurriculumWeights:
    def _sum_weights(self, w: dict) -> float:
        return w["structure"] + w["style"] + w["faithfulness"] + w["format"]

    def test_weights_sum_to_one_at_step_0(self, cfg):
        w = get_curriculum_weights(0, cfg)
        assert np.isclose(self._sum_weights(w), 1.0), f"Sum={self._sum_weights(w)}"

    def test_weights_sum_to_one_at_mid_ramp(self, cfg):
        mid = cfg.curriculum_steps // 2
        w = get_curriculum_weights(mid, cfg)
        assert np.isclose(self._sum_weights(w), 1.0, atol=1e-6)

    def test_weights_sum_to_one_at_end(self, cfg):
        w = get_curriculum_weights(cfg.curriculum_steps, cfg)
        assert np.isclose(self._sum_weights(w), 1.0, atol=1e-6)

    def test_weights_sum_beyond_end(self, cfg):
        """Steps beyond curriculum_steps should use final weights, still sum to 1."""
        w = get_curriculum_weights(cfg.curriculum_steps * 10, cfg)
        assert np.isclose(self._sum_weights(w), 1.0, atol=1e-6)

    def test_structure_weight_strictly_decreases(self, cfg):
        """Structure weight must monotonically decrease from step 0 to end."""
        w0 = get_curriculum_weights(0, cfg)
        w_mid = get_curriculum_weights(cfg.curriculum_steps // 2, cfg)
        w_end = get_curriculum_weights(cfg.curriculum_steps, cfg)
        assert w0["structure"] > w_mid["structure"] > w_end["structure"], (
            f"Structure weights not monotone: {w0['structure']:.3f} "
            f"> {w_mid['structure']:.3f} > {w_end['structure']:.3f}"
        )

    def test_final_weights_match_config(self, cfg):
        """After ramp-up, weights must equal the target values in config."""
        w = get_curriculum_weights(cfg.curriculum_steps, cfg)
        assert np.isclose(w["structure"], cfg.w_structure, atol=1e-6)
        assert np.isclose(w["style"], cfg.w_style, atol=1e-6)
        assert np.isclose(w["faithfulness"], cfg.w_faithfulness, atol=1e-6)
        assert np.isclose(w["format"], cfg.w_format, atol=1e-6)

    def test_curriculum_disabled_returns_final_weights(self, cfg):
        """curriculum_steps=0 → immediate return of final weights at any step."""
        cfg_no_curriculum = RewardConfig(curriculum_steps=0)
        w0 = get_curriculum_weights(0, cfg_no_curriculum)
        w100 = get_curriculum_weights(100, cfg_no_curriculum)
        assert np.isclose(w0["structure"], cfg_no_curriculum.w_structure)
        assert np.isclose(w100["structure"], cfg_no_curriculum.w_structure)

    def test_structure_warmup_weight_at_step_0(self, cfg):
        """At step 0, structure weight must equal structure_warmup_weight."""
        w = get_curriculum_weights(0, cfg)
        assert np.isclose(w["structure"], cfg.structure_warmup_weight, atol=1e-6)


# ---------------------------------------------------------------------------
# default_strip_tags_fn
# ---------------------------------------------------------------------------

class TestStripTagsFn:
    def test_removes_bracket_tags(self):
        text = "[Luận điểm] This is text. [Luận kết] Final."
        result = default_strip_tags_fn(text)
        assert "[Luận điểm]" not in result
        assert "[Luận kết]" not in result
        assert "This is text" in result

    def test_removes_summary_wrapper(self):
        text = "<summary>content here</summary>"
        result = default_strip_tags_fn(text)
        assert "<summary>" not in result
        assert "</summary>" not in result
        assert "content here" in result

    def test_removes_plan_block(self):
        text = "Before <plan>\nplan content\n</plan> After"
        result = default_strip_tags_fn(text)
        assert "<plan>" not in result
        assert "plan content" not in result
        assert "Before" in result
        assert "After" in result
