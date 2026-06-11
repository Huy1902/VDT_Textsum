"""
GRPO prompt pool preparation for controllable Vietnamese text summarization.

Loads raw documents from Vietnews (de-segmented) and WikiLingua that were NOT
consumed by the SFT pipeline, samples 10,000, truncates to 1024 tokens using
the Qwen3 tokenizer, assigns a random target style, and outputs prompt-only
JSONL for TRL GRPO training.
"""

import os
import json
import glob
import random
import hashlib
from tqdm import tqdm

import pandas as pd
from transformers import AutoTokenizer

# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────

DATASET_ROOT = os.path.join(os.path.dirname(__file__), "dataset")
SFT_DIR      = os.path.join(os.path.dirname(__file__), "sft_style_data")
OUTPUT_DIR   = os.path.join(os.path.dirname(__file__), "sft_style_data")

TOKENIZER_NAME     = "Qwen/Qwen3-4B"
MAX_CONTEXT_TOKENS = 1024
GRPO_SAMPLE_SIZE   = 10_000
SEED               = 42

STYLES = [
    "báo chí",       # journalism / news
    "sinh hoạt",     # everyday / conversational
    "chính luận",    # political commentary / editorial
    "khoa học",      # scientific / academic
    "hành chính",    # administrative / bureaucratic
]


# ──────────────────────────────────────────────
# 1. Dataset Loaders (source-only, no summaries needed)
# ──────────────────────────────────────────────

def desegment(text: str) -> str:
    """Remove VnCoreNLP-style word segmentation (replace _ with space)."""
    if not isinstance(text, str):
        return ""
    return text.replace("_", " ")


def load_vietnews_all() -> list[dict]:
    """Load ALL Vietnews .txt.seg files across all splits (de-segmented).

    Unlike the SFT loader which caps at 500/split, this loads every file
    to maximize the GRPO prompt pool.
    """
    base = os.path.join(DATASET_ROOT, "vietnews-master", "data")
    records = []
    for split in ["train_tokenized", "val_tokenized", "test_tokenized"]:
        split_dir = os.path.join(base, split)
        if not os.path.isdir(split_dir):
            continue
        files = sorted(glob.glob(os.path.join(split_dir, "*.txt.seg")))
        for fp in tqdm(files, desc=f"  vietnews/{split}", leave=False):
            with open(fp, "r", encoding="utf-8") as f:
                lines = f.read().splitlines()
            if len(lines) >= 3:
                body = desegment(" ".join(lines[4:]))
                if body.strip():
                    records.append({
                        "source_text": body,
                        "domain": "vietnews",
                    })
    return records


def load_wikilingua_all() -> list[dict]:
    """Load ALL WikiLingua Vietnamese documents from JSON-lines files."""
    wiki_dir = os.path.join(DATASET_ROOT, "wikilingua")
    records = []
    for fname in ["train.json", "val.json", "test.json"]:
        fpath = os.path.join(wiki_dir, fname)
        if not os.path.isfile(fpath):
            continue
        with open(fpath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                source = " ".join(obj.get("src", []))
                if source.strip():
                    records.append({
                        "source_text": source,
                        "domain": "wikilingua",
                    })
    return records


# ──────────────────────────────────────────────
# 2. SFT Exclusion Set
# ──────────────────────────────────────────────

def _text_hash(text: str) -> str:
    """Deterministic hash of text for fast deduplication."""
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def load_sft_source_hashes() -> set[str]:
    """Build a set of MD5 hashes from source texts used in SFT train+test.

    We extract the user message content from each SFT record's messages
    array, which contains the original source_text.
    """
    hashes = set()
    for fname in ["sft_train.jsonl", "sft_test.jsonl"]:
        fpath = os.path.join(SFT_DIR, fname)
        if not os.path.isfile(fpath):
            continue
        with open(fpath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                # Extract the user message (source text) from messages array
                for msg in obj.get("messages", []):
                    if msg.get("role") == "user":
                        hashes.add(_text_hash(msg["content"]))
                        break
    return hashes


# ──────────────────────────────────────────────
# 3. Tokenizer-based Truncation
# ──────────────────────────────────────────────

def truncate_to_tokens(
    text: str,
    tokenizer,
    max_tokens: int = MAX_CONTEXT_TOKENS,
) -> str:
    """Truncate text to exactly max_tokens using the model tokenizer.

    This gives a precise token count aligned with the target model's
    vocabulary, unlike whitespace splitting.
    """
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    if len(token_ids) <= max_tokens:
        return text
    truncated_ids = token_ids[:max_tokens]
    return tokenizer.decode(truncated_ids, skip_special_tokens=True)


# ──────────────────────────────────────────────
# 4. GRPO Prompt Formatting
# ──────────────────────────────────────────────

def format_grpo_prompt(source_text: str, style: str) -> dict:
    """Format a document as a TRL-compatible prompt-only messages record.

    Contains system + user messages. No assistant response — GRPO
    generates completions via the policy model during training.
    """
    return {
        "messages": [
            {
                "role": "system",
                "content": (
                    f"Bạn là trợ lý tóm tắt văn bản tiếng Việt. "
                    f"Hãy tóm tắt văn bản sau theo phong cách: {style}."
                ),
            },
            {
                "role": "user",
                "content": source_text,
            },
        ],
        "style": style,
    }


# ──────────────────────────────────────────────
# 5. Main Pipeline
# ──────────────────────────────────────────────

def main():
    random.seed(SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ── Step 1: Load all Vietnews + WikiLingua ──
    print("=" * 60)
    print("Step 1: Loading raw documents (Vietnews + WikiLingua)")
    print("=" * 60)

    vn_records = load_vietnews_all()
    print(f"  vietnews:   {len(vn_records):>6d} documents")

    wl_records = load_wikilingua_all()
    print(f"  wikilingua: {len(wl_records):>6d} documents")

    all_records = vn_records + wl_records
    print(f"  TOTAL:      {len(all_records):>6d} documents")

    # ── Step 2: Exclude documents already used in SFT ──
    print("\n" + "=" * 60)
    print("Step 2: Excluding SFT-consumed documents")
    print("=" * 60)

    sft_hashes = load_sft_source_hashes()
    print(f"  SFT source hashes loaded: {len(sft_hashes)}")

    before = len(all_records)
    all_records = [
        rec for rec in all_records
        if _text_hash(rec["source_text"]) not in sft_hashes
    ]
    excluded = before - len(all_records)
    print(f"  Excluded: {excluded} documents")
    print(f"  Remaining pool: {len(all_records)} documents")

    if len(all_records) < GRPO_SAMPLE_SIZE:
        print(f"  WARNING: Pool ({len(all_records)}) < target ({GRPO_SAMPLE_SIZE}). "
              f"Using all available documents.")

    # ── Step 3: Random sample of 10,000 ──
    print("\n" + "=" * 60)
    print(f"Step 3: Sampling {GRPO_SAMPLE_SIZE:,} documents")
    print("=" * 60)

    if len(all_records) >= GRPO_SAMPLE_SIZE:
        sampled = random.sample(all_records, GRPO_SAMPLE_SIZE)
    else:
        sampled = all_records

    domain_counts = {}
    for rec in sampled:
        domain_counts[rec["domain"]] = domain_counts.get(rec["domain"], 0) + 1
    for domain, count in sorted(domain_counts.items()):
        print(f"  {domain:>12s}: {count:>6d}")
    print(f"  {'TOTAL':>12s}: {len(sampled):>6d}")

    # ── Step 4: Tokenizer-based truncation to 1024 tokens ──
    print("\n" + "=" * 60)
    print("Step 4: Loading tokenizer and truncating to 1024 tokens")
    print("=" * 60)

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME, trust_remote_code=True)
    print(f"  Tokenizer: {TOKENIZER_NAME} (vocab size: {tokenizer.vocab_size:,})")

    for rec in tqdm(sampled, desc="  Truncating"):
        rec["source_text"] = truncate_to_tokens(
            rec["source_text"], tokenizer, MAX_CONTEXT_TOKENS
        )

    # Verify truncation
    token_lengths = [
        len(tokenizer.encode(rec["source_text"], add_special_tokens=False))
        for rec in sampled
    ]
    print(f"  Token count stats after truncation:")
    print(f"    min={min(token_lengths)}, max={max(token_lengths)}, "
          f"mean={sum(token_lengths)/len(token_lengths):.0f}")

    # ── Step 5: Assign random styles and format GRPO prompts ──
    print("\n" + "=" * 60)
    print("Step 5: Assigning styles and formatting GRPO prompts")
    print("=" * 60)

    formatted = []
    for rec in sampled:
        style = random.choice(STYLES)
        formatted.append(format_grpo_prompt(rec["source_text"], style))

    style_counts = {}
    for rec in formatted:
        style_counts[rec["style"]] = style_counts.get(rec["style"], 0) + 1
    for style in STYLES:
        print(f"  {style:>12s}: {style_counts.get(style, 0)}")
    print(f"  {'TOTAL':>12s}: {len(formatted)}")

    # ── Step 6: Save to JSONL ──
    print("\n" + "=" * 60)
    print("Step 6: Saving grpo_prompts.jsonl")
    print("=" * 60)

    output_path = os.path.join(OUTPUT_DIR, "grpo_prompts.jsonl")
    with open(output_path, "w", encoding="utf-8") as f:
        for rec in formatted:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    file_size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"  Saved: {output_path}")
    print(f"  Records: {len(formatted):,}")
    print(f"  File size: {file_size_mb:.1f} MB")

    # ── Step 7: Mock test — verify schema ──
    print("\n" + "=" * 60)
    print("Step 7: Mock test — schema verification")
    print("=" * 60)
    mock_test()

    print("\nDone.")


# ──────────────────────────────────────────────
# 6. Mock Test
# ──────────────────────────────────────────────

def mock_test():
    """Load the first 2 rows of sft_test.jsonl and grpo_prompts.jsonl,
    print their structure to verify TRL schema compatibility.

    TRL SFT expects: messages = [system, user, assistant]
    TRL GRPO expects: messages = [system, user]  (prompt-only, no response)
    """
    files_to_check = {
        "sft_test.jsonl": os.path.join(SFT_DIR, "sft_test.jsonl"),
        "grpo_prompts.jsonl": os.path.join(OUTPUT_DIR, "grpo_prompts.jsonl"),
    }

    for label, fpath in files_to_check.items():
        print(f"\n  ── {label} ──")
        if not os.path.isfile(fpath):
            print(f"    FILE NOT FOUND: {fpath}")
            continue

        with open(fpath, "r", encoding="utf-8") as f:
            rows = []
            for i, line in enumerate(f):
                if i >= 2:
                    break
                rows.append(json.loads(line.strip()))

        for i, row in enumerate(rows):
            print(f"\n    Row {i}:")
            print(f"      Top-level keys: {list(row.keys())}")
            messages = row.get("messages", [])
            print(f"      messages count: {len(messages)}")
            for j, msg in enumerate(messages):
                role = msg.get("role", "?")
                content_preview = msg.get("content", "")[:80]
                print(f"        [{j}] role={role:>9s} | content={content_preview}...")
            if "style" in row:
                print(f"      style: {row['style']}")
            if "domain" in row:
                print(f"      domain: {row['domain']}")
            if "similarity" in row:
                print(f"      similarity: {row['similarity']:.4f}")

    # Validate structural expectations
    print("\n  ── Schema validation ──")
    grpo_path = files_to_check["grpo_prompts.jsonl"]
    sft_path = files_to_check["sft_test.jsonl"]
    ok = True

    if os.path.isfile(grpo_path):
        with open(grpo_path, "r", encoding="utf-8") as f:
            row = json.loads(f.readline().strip())
        roles = [m["role"] for m in row["messages"]]
        if roles == ["system", "user"]:
            print("    ✓ grpo_prompts.jsonl: prompt-only [system, user] — correct for GRPO")
        else:
            print(f"    ✗ grpo_prompts.jsonl: unexpected roles {roles}")
            ok = False
        if "assistant" in roles:
            print("    ✗ grpo_prompts.jsonl: contains assistant response — should be prompt-only!")
            ok = False
    else:
        print(f"    ✗ grpo_prompts.jsonl not found")
        ok = False

    if os.path.isfile(sft_path):
        with open(sft_path, "r", encoding="utf-8") as f:
            row = json.loads(f.readline().strip())
        roles = [m["role"] for m in row["messages"]]
        if roles == ["system", "user", "assistant"]:
            print("    ✓ sft_test.jsonl: full conversation [system, user, assistant] — correct for SFT")
        else:
            print(f"    ✗ sft_test.jsonl: unexpected roles {roles}")
            ok = False
    else:
        print(f"    ✗ sft_test.jsonl not found")
        ok = False

    if ok:
        print("    ✓ All schemas match HuggingFace TRL requirements")
    else:
        print("    ✗ Schema validation failed — check output above")


if __name__ == "__main__":
    main()
