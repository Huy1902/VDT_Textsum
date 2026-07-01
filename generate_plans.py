"""
generate_plans.py — One-off offline script to pre-generate <plan> blocks
using the frozen Model 2 (Extractor) over the GRPO prompt pool.

Run ONCE before starting GRPO training. Results are cached to disk as JSONL.
This script MUST NOT be called inside the GRPO training loop.

Usage:
    conda run -n textsum python generate_plans.py \
        --input sft_style_data/grpo_prompts.jsonl \
        --output sft_style_data/grpo_prompts_with_plans.jsonl \
        --extractor-path extractor \
        --batch-size 4

Requirements:
    - sentencepiece (for Qwen tokenizer)  → pip install sentencepiece
    - protobuf                            → pip install protobuf
    Both are now listed in requirements_sft.txt.
"""

import os
import json
import argparse
import re
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

# ── Extractor system prompt ──────────────────────────────────────────────────
EXTRACTOR_SYSTEM = (
    "Bạn là một mô hình AI chuyên trích xuất thông tin tiếng Việt. "
    "Nhiệm vụ của bạn là xác định chuỗi cấu trúc dựa trên văn phong được yêu cầu, "
    "sau đó trích xuất 2-3 câu then chốt nhất từ văn bản gốc."
)

# ── Abstractor system prompt (written into the output for use in GRPO training) ──
ABSTRACTOR_SYSTEM = (
    "Bạn là một mô hình AI chuyên tóm tắt văn bản tiếng Việt. "
    "Bạn phải viết bản tóm tắt trừu tượng tuân thủ nghiêm ngặt chuỗi cấu trúc được yêu cầu, "
    "sử dụng thông tin từ bản kế hoạch <plan> và văn bản gốc. "
    "Wrap bản tóm tắt trong thẻ <summary>...</summary>."
)

# Regex to strip <think>...</think> blocks emitted by Qwen3 (thinking mode artefacts)
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
# Regex to extract [Cấu trúc: ...] tag from extractor output
_STRUCTURE_RE = re.compile(r"\[Cấu trúc:\s*([^\]]+)\]", re.IGNORECASE)


def parse_extractor_output(raw: str) -> tuple[str, str]:
    """
    Returns (structure_label, plan_body).
    Strips <think> blocks first, then extracts [Cấu trúc: ...] label if present.
    Remaining text is used as the plan body.
    """
    raw = _THINK_RE.sub("", raw).strip()
    m = _STRUCTURE_RE.search(raw)
    if m:
        structure = m.group(1).strip()
        after = raw[m.end():].strip()
    else:
        structure = "default"
        after = raw
    return structure, after


def get_source_text(record: dict) -> str:
    """Extract the user message content (= source text) from a messages record."""
    for msg in record.get("messages", []):
        if msg.get("role") == "user":
            return msg.get("content", "")
    return ""


def build_abstractor_user_message(
    source_text: str,
    style: str,
    structure: str,
    plan_body: str,
) -> str:
    style_display = style.replace("_", " ").title()
    return (
        f"[Văn phong: {style_display}]\n"
        f"[Cấu trúc: {structure}]\n\n"
        f"<plan>\n{plan_body}\n</plan>\n\n"
        f"Văn bản gốc:\n{source_text}"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Pre-generate <plan> blocks using frozen Model 2 (Extractor)."
    )
    parser.add_argument(
        "--input",
        type=str,
        default="sft_style_data/grpo_prompts.jsonl",
        help="JSONL file with raw GRPO prompts (output of prep_grpo_data.py).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="sft_style_data/grpo_prompts_with_plans.jsonl",
        help="Output JSONL with plan + abstractor-formatted messages.",
    )
    parser.add_argument(
        "--extractor-path",
        type=str,
        default="extractor",
        help="Local path (or HuggingFace repo ID) of the frozen Qwen extractor.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Inference batch size for extractor (reduce if OOM).",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=512,
        help="Max tokens for extractor generation.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="If set, skip records that already have a 'plan' key in the output file.",
    )
    args = parser.parse_args()

    # ── Load extractor ────────────────────────────────────────────────────────
    print(f"Loading extractor tokenizer from {args.extractor_path!r}...")
    # sentencepiece must be installed — add to requirements_sft.txt if missing
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(
        args.extractor_path, trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    print(f"Loading extractor model (device={device})...")
    model = AutoModelForCausalLM.from_pretrained(
        args.extractor_path,
        device_map=device,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        trust_remote_code=True,
    )
    model.eval()

    # ── Load input records ────────────────────────────────────────────────────
    if not os.path.exists(args.input):
        raise FileNotFoundError(
            f"Input file not found: {args.input!r}. "
            "Run prep_grpo_data.py first to generate the GRPO prompt pool."
        )

    print(f"Reading prompts from {args.input!r}...")
    records = []
    with open(args.input, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    print(f"  Loaded {len(records)} records.")

    # ── Optional resume: skip already-processed records ───────────────────────
    already_done: set[int] = set()
    if args.resume and os.path.exists(args.output):
        print(f"Resume mode: scanning {args.output!r} for completed records...")
        with open(args.output, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if line.strip():
                    obj = json.loads(line)
                    if obj.get("plan"):
                        already_done.add(i)
        print(f"  Skipping {len(already_done)} already-processed records.")

    pending = [
        (i, rec) for i, rec in enumerate(records) if i not in already_done
    ]
    print(f"  Processing {len(pending)} records...")

    # ── Batch inference ───────────────────────────────────────────────────────
    for batch_start in tqdm(range(0, len(pending), args.batch_size), desc="Generating plans"):
        batch = pending[batch_start: batch_start + args.batch_size]

        prompts = []
        for _, rec in batch:
            source_text = get_source_text(rec)
            style_display = rec.get("style", "").replace("_", " ").title()
            user_content = f"[Văn phong: {style_display}]\n\nVăn bản gốc:\n{source_text}"
            messages = [
                {"role": "system", "content": EXTRACTOR_SYSTEM},
                {"role": "user", "content": user_content},
            ]
            prompts.append(
                tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            )

        inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(device)

        with torch.inference_mode():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                temperature=0.3,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
            )

        for j, (orig_idx, rec) in enumerate(batch):
            new_ids = out_ids[j][inputs["input_ids"].shape[-1]:]
            raw = tokenizer.decode(new_ids, skip_special_tokens=True)
            structure, plan_body = parse_extractor_output(raw)

            rec["target_structure"] = structure
            rec["plan"] = f"<plan>\n{plan_body}\n</plan>"

            # Reformat messages for the Abstractor (Model 3) GRPO training
            source_text = get_source_text(rec)
            style = rec.get("style", "báo chí")
            rec["messages"] = [
                {"role": "system", "content": ABSTRACTOR_SYSTEM},
                {
                    "role": "user",
                    "content": build_abstractor_user_message(
                        source_text, style, structure, plan_body
                    ),
                },
            ]
            records[orig_idx] = rec

    # ── Save output ───────────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    print(f"Saving {len(records)} records to {args.output!r}...")
    with open(args.output, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Quick schema check on first record
    first = records[0]
    assert "messages" in first, "Output missing 'messages' key"
    assert "plan" in first, "Output missing 'plan' key"
    assert "style" in first, "Output missing 'style' key"
    assert "target_structure" in first, "Output missing 'target_structure' key"
    roles = [m["role"] for m in first["messages"]]
    assert roles == ["system", "user"], f"Expected [system, user] messages, got {roles}"

    print(f"\nDone. Schema check passed.")
    print(f"  Output: {args.output}")
    print(f"  First record keys: {list(first.keys())}")
    print(f"  Messages roles: {roles}")
    print(f"  Target structure: {first.get('target_structure')}")


if __name__ == "__main__":
    main()
