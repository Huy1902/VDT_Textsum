"""
smoke_test_reward_pipeline.py — End-to-end sanity check for the GRPO reward pipeline.

Runs a single fake batch through the full reward computation path without
loading any real models. Stubs the style classifier with fake softmax probs.
Prints a readable table with per-completion reward components and advantages.

Run with:
    conda run -n textsum python smoke_test_reward_pipeline.py

Expected output: no errors, table with 5 rows, advantages column present.
"""

import sys
import numpy as np

from reward_function import (
    RewardConfig,
    compute_total_reward,
    compute_group_advantages,
    get_curriculum_weights,
    default_strip_tags_fn,
)


# ---------------------------------------------------------------------------
# Fake data
# ---------------------------------------------------------------------------

PLAN_TEXT_RAW = (
    "Sáng ngày 15/12, tại tỉnh Bình Dương, Công ty Cổ phần Xây dựng Coteccons (HoSE: CTD) đã cùng với Chủ đầu tư là Tập đoàn Lê Phong tổ chức lễ khởi công dự án khu căn hộ cao cấp The Emerald 68. "
    "Dự án The Emerald 68 tọa lạc tại vị trí đắc địa trên đại lộ Bình Dương, có tổng vốn đầu tư hơn 2.000 tỷ đồng. "
    "Khu đất để xây dựng dự án có quy mô rộng gần 8.000m2, dự kiến sẽ cung cấp ra thị trường gần 800 căn hộ chất lượng cao. "
    "Đây là dự án trọng điểm đánh dấu sự hợp tác chiến lược giữa Coteccons trong vai trò tổng thầu và Lê Phong, nhằm mang đến không gian sống đẳng cấp và tiện nghi cho cư dân."
)

TARGET_STRUCTURE = "inverted-pyramid"   # uses [Tiêu điểm], [Bối cảnh], [Chi tiết]
TARGET_STYLE_IDX = 0                    # báo chí

COMPLETIONS = [
    # 0. Perfect — concise summary, right structure, high style score
    (
        "<summary>\n"
        "[Tiêu điểm] Coteccons và Lê Phong khởi công dự án căn hộ The Emerald 68 tại Bình Dương.\n"
        "[Bối cảnh] Đây là dự án trọng điểm, đánh dấu sự hợp tác chiến lược giữa hai đơn vị lớn.\n"
        "[Chi tiết] Dự án có tổng mức đầu tư hơn 2.000 tỷ đồng, được xây dựng trên diện tích gần 8.000m2.\n"
        "</summary>"
    ),
    # 1. Good structure, wrong style (low style prob)
    (
        "<summary>\n"
        "[Tiêu điểm] Coteccons làm dự án mới.\n"
        "[Bối cảnh] Khởi công chung cư.\n"
        "[Chi tiết] Có vốn 2k tỷ và 8k m2.\n"
        "</summary>"
    ),
    # 2. Copy-pasted plan — compression penalty should apply, poor abstractive style
    (
        "<summary>\n"
        "[Tiêu điểm] Sáng ngày 15/12, tại tỉnh Bình Dương, Công ty Cổ phần Xây dựng Coteccons (HoSE: CTD) đã cùng với Chủ đầu tư là Tập đoàn Lê Phong tổ chức lễ khởi công dự án khu căn hộ cao cấp The Emerald 68.\n"
        "[Bối cảnh] Dự án The Emerald 68 tọa lạc tại vị trí đắc địa trên đại lộ Bình Dương, có tổng vốn đầu tư hơn 2.000 tỷ đồng.\n"
        "[Chi tiết] Khu đất để xây dựng dự án có quy mô rộng gần 8.000m2, dự kiến sẽ cung cấp ra thị trường gần 800 căn hộ chất lượng cao. Đây là dự án trọng điểm đánh dấu sự hợp tác chiến lược giữa Coteccons trong vai trò tổng thầu và Lê Phong, nhằm mang đến không gian sống đẳng cấp và tiện nghi cho cư dân.\n"
        "</summary>"
    ),
    # 3. No wrapper tags, no structure — worst case
    "Coteccons và Lê Phong khởi công dự án 2000 tỷ. Rất to.",
    # 4. Has wrapper but no structure tags, too short
    "<summary>Dự án mới khởi công.</summary>",
]

# Fake softmax probs for báo chí (class 0) per completion
FAKE_PROBS = [
    np.array([0.90, 0.05, 0.03, 0.01, 0.01]),  # 0: great
    np.array([0.10, 0.80, 0.05, 0.03, 0.02]),  # 1: wrong style
    np.array([0.40, 0.30, 0.10, 0.10, 0.10]),  # 2: copy-paste (lacks abstractive news style)
    np.array([0.40, 0.30, 0.10, 0.10, 0.10]),  # 3: uncertain
    np.array([0.20, 0.20, 0.20, 0.20, 0.20]),  # 4: random
]


# ---------------------------------------------------------------------------
# Stubbed classifier (mimics build_style_classifier_fn output)
# ---------------------------------------------------------------------------

def make_stubbed_classify(probs_array: np.ndarray):
    """Returns a closure that ignores text and returns preset probs."""
    def _classify(_text: str) -> np.ndarray:
        return probs_array
    return _classify


# ---------------------------------------------------------------------------
# Optional Vietnamese segmenter (skip gracefully if not available)
# ---------------------------------------------------------------------------

def try_load_segment_fn():
    try:
        from underthesea import word_tokenize
        def _seg(text: str) -> str:
            return " ".join(word_tokenize(text))
        print("[OK] underthesea loaded for Vietnamese segmentation.")
        return _seg
    except ImportError:
        print("[WARN] underthesea not available — faithfulness uses naive split.")
        return None


# ---------------------------------------------------------------------------
# Smoke test runner
# ---------------------------------------------------------------------------

def smoke_test():
    print("=" * 70)
    print("  GRPO Reward Pipeline Smoke Test")
    print("=" * 70)

    cfg = RewardConfig()
    segment_fn = try_load_segment_fn()
    step = 0

    # Pre-segment plan once (mimics the adapter's plan cache)
    if segment_fn is not None:
        plan_text = segment_fn(PLAN_TEXT_RAW)
    else:
        plan_text = PLAN_TEXT_RAW

    weights = get_curriculum_weights(step, cfg)
    print(f"\nCurriculum weights at step {step}:")
    for k, v in weights.items():
        print(f"  {k:>14s}: {v:.3f}")

    rows = []
    total_rewards = []

    for i, completion in enumerate(COMPLETIONS):
        classify_fn = make_stubbed_classify(FAKE_PROBS[i])

        result = compute_total_reward(
            text=completion,
            plan_text=plan_text,
            structure_key=TARGET_STRUCTURE,
            target_style_idx=TARGET_STYLE_IDX,
            style_classifier_fn=classify_fn,
            strip_tags_fn=default_strip_tags_fn,
            cfg=cfg,
            step=step,
            segment_fn=segment_fn,
        )

        total_rewards.append(result["r_total"])
        rows.append({
            "idx": i,
            "r_structure":   round(result["r_structure"], 4),
            "r_style":       round(result["r_style"], 4),
            "r_faithfulness": round(result["r_faithfulness"], 4),
            "r_format":      round(result["r_format"], 4),
            "r_total":       round(result["r_total"], 4),
        })

    # Compute group advantages
    advantages = compute_group_advantages(total_rewards, cfg)
    for i, adv in enumerate(advantages):
        rows[i]["advantage"] = round(float(adv), 4)

    # Print table
    print(f"\n{'idx':>3}  {'r_struct':>8}  {'r_style':>7}  {'r_faith':>7}  "
          f"{'r_format':>8}  {'r_total':>7}  {'advantage':>9}")
    print("-" * 68)
    for row in rows:
        print(
            f"{row['idx']:>3}  "
            f"{row['r_structure']:>8.4f}  "
            f"{row['r_style']:>7.4f}  "
            f"{row['r_faithfulness']:>7.4f}  "
            f"{row['r_format']:>8.4f}  "
            f"{row['r_total']:>7.4f}  "
            f"{row['advantage']:>9.4f}"
        )

    print("\n" + "=" * 70)

    # ── Assertions ─────────────────────────────────────────────────────────────
    errors = []

    # Perfect completion (idx=0) should have the highest total reward
    best_idx = int(np.argmax([r["r_total"] for r in rows]))
    if best_idx != 0:
        errors.append(
            f"Expected completion 0 to have highest r_total, but idx {best_idx} won."
        )

    # Worst completion (idx=3, no tags, no wrapper) should have the lowest total
    worst_idx = int(np.argmin([r["r_total"] for r in rows]))
    if worst_idx not in (3, 4):  # either of the two bad completions
        errors.append(
            f"Expected completion 3 or 4 to have lowest r_total, got idx {worst_idx}."
        )

    # Advantages must be finite
    if not np.isfinite(advantages).all():
        errors.append(f"Non-finite advantages: {advantages}")

    # r_total must be in [-1.5, 1.0] (format floor is -1.0, weighted)
    for row in rows:
        if not (-2.0 <= row["r_total"] <= 1.0):
            errors.append(f"r_total={row['r_total']} out of expected range for idx={row['idx']}")

    if errors:
        print("\n[FAIL] Smoke test detected issues:")
        for e in errors:
            print(f"  ✗ {e}")
        sys.exit(1)
    else:
        print("[PASS] All smoke test assertions passed.\n")


if __name__ == "__main__":
    smoke_test()
