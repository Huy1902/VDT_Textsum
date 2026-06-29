"""
SFT data synthesis for Vietnamese text summarization.

Goal: maximize summarization capability of the fine-tuned model.

Pipeline (1 source → 1 training sample):
  1. Load all available source texts from native domain datasets.
  2. Heuristic rule-based structure tagging (no classifier needed).
  3. Single Qwen3-32B call → <plan>{key_sentences}</plan><summary>{summary}</summary>
  4. Cosine-similarity filter (faithfulness quality gate).
  5. Format into HF TRL messages, split train/test, save.

Output format:
  system:    planning-aware summarization system prompt
  user:      [Văn phong gốc / Cấu trúc gốc] + source_text
  assistant: <plan>...</plan><summary>...</summary>
"""

import os
import re
import json
import glob
import random
import asyncio
from typing import Optional

from dotenv import load_dotenv
from tqdm import tqdm
from tenacity import retry, stop_after_attempt, wait_exponential
from openai import AsyncOpenAI
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity as sk_cosine

load_dotenv()

# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────

DATASET_ROOT = os.path.join(os.path.dirname(__file__), "dataset")
OUTPUT_DIR   = os.path.join(os.path.dirname(__file__), "sft_v3")

BASE_URL   = os.getenv("API_BASE_URL", "https://mkp-api.fptcloud.jp")
API_KEY    = os.getenv("FPT_KEY")
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen3-32B")

print(f"Using API Key: {API_KEY[:8]}...")

MAX_CONTEXT_TOKENS   = 1024
SIMILARITY_THRESHOLD = 0.60
# Process ALL available records (no per-style cap). Only sim-filter rejects.
MAX_SAMPLES_PER_STYLE = None   # set to int to hard-cap, None = unlimited
TEST_PER_STYLE        = 20

# Styles (underscored keys used internally; display names used in prompts)
STYLES = [
    "báo_chí",
    "mạng_xã_hội",
    "chính_luận",
    "khoa_học",
    "hành_chính",
]

STYLE_DISPLAY = {
    "báo_chí":     "báo chí",
    "mạng_xã_hội": "mạng xã hội",
    "chính_luận":  "chính luận",
    "khoa_học":    "khoa học",
    "hành_chính":  "hành chính",
}

client = AsyncOpenAI(api_key=API_KEY, base_url=BASE_URL)


# ──────────────────────────────────────────────
# 1. Dataset Loaders
# ──────────────────────────────────────────────

def clean_text(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"\r\n", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def truncate_to_tokens(text: str, max_tokens: int = MAX_CONTEXT_TOKENS) -> str:
    tokens = text.split()
    if len(tokens) <= max_tokens:
        return text
    return " ".join(tokens[:max_tokens])


def load_vims() -> list[dict]:
    vims_dir = os.path.join(DATASET_ROOT, "ViMs-Dataset-master", "ViMs", "ViMs", "original")
    records = []
    if not os.path.isdir(vims_dir):
        return records
    for fp in sorted(glob.glob(os.path.join(vims_dir, "Cluster_*", "original", "*.txt"))):
        with open(fp, encoding="utf-8", errors="replace") as f:
            raw = f.read()
        parts = re.split(r"Content:\r?\n", raw, maxsplit=1)
        content = parts[1].strip() if len(parts) > 1 else "\n".join(raw.splitlines()[6:]).strip()
        content = clean_text(content)
        if len(content) > 100:
            records.append({"source_text": content, "style": "báo_chí", "domain": "vims"})
    return records


def load_legal() -> list[dict]:
    fpath = os.path.join(DATASET_ROOT, "legal_100_summarization.jsonl")
    records = []
    if not os.path.isfile(fpath):
        return records
    with open(fpath, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line.strip())
            content = clean_text(obj.get("content", ""))
            if len(content) > 100:
                records.append({"source_text": content, "style": "hành_chính", "domain": "legal"})
    return records


def load_functional(target_style: str, label_map: str) -> list[dict]:
    fpath = os.path.join(DATASET_ROOT, "functional_styles.jsonl")
    records = []
    if not os.path.isfile(fpath):
        return records
    with open(fpath, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line.strip())
            style = obj.get("style", obj.get("label", "")).strip()
            if style == target_style:
                content = clean_text(obj.get("text", ""))
                if len(content) > 100:
                    records.append({"source_text": content, "style": label_map, "domain": "functional"})
    return records


def load_social() -> list[dict]:
    dir_path = os.path.join(DATASET_ROOT, "raw_data", "DỮ LIỆU MẠNG XÃ HỘI")
    records = []
    if not os.path.isdir(dir_path):
        return records
    try:
        from docx import Document
    except ImportError:
        return records
    for fp in glob.glob(os.path.join(dir_path, "*.docx")):
        try:
            doc = Document(fp)
            parts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
            for tbl in doc.tables:
                for row in tbl.rows:
                    for cell in row.cells:
                        if cell.text.strip():
                            parts.append(cell.text.strip())
            content = clean_text("\n".join(parts))
            if len(content) > 100:
                records.append({"source_text": content, "style": "mạng_xã_hội", "domain": "docx"})
        except Exception:
            pass
    return records


# ──────────────────────────────────────────────
# 2. Rule-Based Origin Structure Tagger
# ──────────────────────────────────────────────
#
# Typology (per build-order step 2):
#   báo_chí    → inverted-pyramid
#   chính_luận → premise-argument-conclusion
#   khoa_học   → problem-method-result
#   hành_chính → directive-formal
#   mạng_xã_hội→ chronological-narrative

# Discourse markers used to detect structure transitions
_MARKERS_PREMISE      = re.compile(r"\b(do đó|vì vậy|vì thế|bởi vì|cho rằng|theo đó)\b", re.I)
_MARKERS_CONCLUSION   = re.compile(r"\b(kết luận|tóm lại|như vậy|vậy nên|nhìn chung)\b", re.I)
_MARKERS_METHOD       = re.compile(r"\b(phương pháp|nghiên cứu|thí nghiệm|khảo sát|phân tích)\b", re.I)
_MARKERS_RESULT       = re.compile(r"\b(kết quả|cho thấy|phát hiện|chứng minh|đạt được)\b", re.I)
_MARKERS_DIRECTIVE    = re.compile(r"\b(điều \d+|khoản \d+|theo quy định|căn cứ|ban hành|quyết định)\b", re.I)

STRUCTURE_LABELS = {
    "báo_chí":     "inverted-pyramid",
    "chính_luận":  "premise-argument-conclusion",
    "khoa_học":    "problem-method-result",
    "hành_chính":  "directive-formal",
    "mạng_xã_hội": "chronological-narrative",
}


def tag_structure(text: str, style: str) -> str:
    """
    Return a structure tag heuristically.
    Falls back to the style-default from STRUCTURE_LABELS.
    Uses discourse-marker signals to refine when style is ambiguous.
    """
    default = STRUCTURE_LABELS.get(style, "unknown")

    sents = [s.strip() for s in re.split(r"[.!?]\s+", text) if s.strip()]
    n = len(sents)
    if n < 3:
        return default

    # Compute sentence positions (normalized 0-1)
    first_third  = sents[: max(1, n // 3)]
    last_third   = sents[max(1, 2 * n // 3) :]
    first_block  = " ".join(first_third)
    last_block   = " ".join(last_third)

    if style == "báo_chí":
        # Lead sentence should carry the most information (inverted pyramid).
        return "inverted-pyramid"

    if style == "chính_luận":
        has_premise    = bool(_MARKERS_PREMISE.search(first_block))
        has_conclusion = bool(_MARKERS_CONCLUSION.search(last_block))
        if has_premise and has_conclusion:
            return "premise-argument-conclusion"
        return default

    if style == "khoa_học":
        has_method = bool(_MARKERS_METHOD.search(text))
        has_result = bool(_MARKERS_RESULT.search(last_block))
        if has_method and has_result:
            return "problem-method-result"
        return default

    if style == "hành_chính":
        has_directive = bool(_MARKERS_DIRECTIVE.search(first_block))
        return "directive-formal" if has_directive else default

    return default  # mạng_xã_hội → chronological-narrative


# ──────────────────────────────────────────────
# 3. System & User Prompt Templates
# ──────────────────────────────────────────────

SYSTEM_PROMPT = (
    "Bạn là một trợ lý AI chuyên tóm tắt văn bản tiếng Việt. "
    "Bạn phải luôn lập kế hoạch bằng cách trích xuất các câu quan trọng nhất từ văn bản gốc "
    "vào thẻ <plan>, sau đó mới viết bản tóm tắt cuối cùng vào thẻ <summary>."
)



def build_user_message(
    source_text: str,
    origin_style: str,
    origin_structure: str,
) -> str:
    """User turn: domain context header + source text."""
    return (
        f"[Văn phong gốc: {origin_style}]\n"
        f"[Cấu trúc gốc: {origin_structure}]\n\n"
        f"Văn bản gốc:\n{source_text}"
    )


def build_assistant_message(key_sentences: str, reference_summary: str) -> str:
    return (
        f"<plan>\n{key_sentences}\n</plan>\n"
        f"<summary>\n{reference_summary}\n</summary>"
    )


def strip_thinking(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def parse_plan_summary(text: str) -> tuple[str, str]:
    """Extract <plan> and <summary> blocks from model output."""
    plan_match = re.search(r"<plan>(.*?)</plan>", text, re.DOTALL)
    summ_match = re.search(r"<summary>(.*?)</summary>", text, re.DOTALL)
    plan = plan_match.group(1).strip() if plan_match else ""
    summ = summ_match.group(1).strip() if summ_match else ""
    return plan, summ


# ──────────────────────────────────────────────
# 4. LLM API Call (single-pass)
# ──────────────────────────────────────────────

@retry(stop=stop_after_attempt(5), wait=wait_exponential(multiplier=1, min=2, max=30))
async def call_plan_and_summarize(user_message: str) -> str:
    """
    Single Qwen call: the model receives the full user message and
    responds with the complete <plan>/<summary> block in one pass.
    Qwen3-32B is capable of following the template without prefix injection.
    """
    response = await client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user_message},
        ],
        temperature=0.4,
        max_tokens=1536,
    )
    raw = response.choices[0].message.content or ""
    return strip_thinking(raw)


# ──────────────────────────────────────────────
# 5. Async Summarization Loop
# ──────────────────────────────────────────────

async def process_record(
    rec: dict,
    sem: asyncio.Semaphore,
) -> Optional[dict]:
    """
    Single-call pipeline per record:
      Qwen3-32B receives the full user message and emits
      <plan>{key_sentences}</plan><summary>{summary}</summary> in one pass.
    """
    async with sem:
        try:
            origin_style     = STYLE_DISPLAY.get(rec["style"], rec["style"])
            origin_structure = tag_structure(rec["source_text"], rec["style"])

            user_msg = build_user_message(
                source_text=rec["source_text"],
                origin_style=origin_style,
                origin_structure=origin_structure,
            )

            raw_output = await call_plan_and_summarize(user_msg)
            key_sentences, summary_body = parse_plan_summary(raw_output)

            if not key_sentences.strip() or not summary_body.strip():
                return None

            return {
                "source_text":       rec["source_text"],
                "key_sentences":     key_sentences,
                "generated_summary": summary_body,
                "origin_style":      origin_style,
                "origin_structure":  origin_structure,
                "style":             rec["style"],
                "domain":            rec["domain"],
            }
        except Exception as e:
            print(f"  API error for style={rec['style']}: {e}")
            return None


async def summarize_dataset(
    records: list[dict],
    sim_model: SentenceTransformer,
    concurrency: int = 30,
    max_per_style: Optional[int] = None,
) -> list[dict]:
    """
    Flat 1-in → 1-out pipeline.
    Every source record gets one API call; the sim-filter is the only rejection gate.
    max_per_style=None means process all available records (recommended).
    """
    sem = asyncio.Semaphore(concurrency)
    random.shuffle(records)   # randomize order for balanced batching

    # Optional hard cap per style
    count_by_style: dict[str, int] = {s: 0 for s in STYLES}
    filtered: list[dict] = []
    if max_per_style is not None:
        for r in records:
            if count_by_style.get(r["style"], 0) < max_per_style:
                filtered.append(r)
                count_by_style[r["style"]] = count_by_style.get(r["style"], 0) + 1
        records = filtered

    pbar = tqdm(total=len(records), desc="Generating plan+summary")
    results: list[dict] = []
    BATCH = 60

    for i in range(0, len(records), BATCH):
        batch = records[i : i + BATCH]
        outcomes = await asyncio.gather(*[process_record(r, sem) for r in batch])
        valid = [o for o in outcomes if o is not None]

        if valid:
            src_texts = [v["source_text"]       for v in valid]
            sum_texts = [v["generated_summary"]  for v in valid]
            embeds = sim_model.encode(
                src_texts + sum_texts, convert_to_numpy=True, batch_size=64
            )
            n = len(valid)
            src_e, sum_e = embeds[:n], embeds[n:]
            for j, outcome in enumerate(valid):
                sim = float(sk_cosine([src_e[j]], [sum_e[j]])[0][0])
                if sim >= SIMILARITY_THRESHOLD:
                    outcome["similarity"] = sim
                    results.append(outcome)

        pbar.update(len(batch))

    pbar.close()
    return results


# ──────────────────────────────────────────────
# 6. Format for HF TRL
# ──────────────────────────────────────────────

def format_trl_messages(rec: dict) -> dict:
    """Produce the HF TRL messages record in the <plan>/<summary> format."""
    user_content = build_user_message(
        source_text=rec["source_text"],
        origin_style=rec["origin_style"],
        origin_structure=rec["origin_structure"],
    )
    assistant_content = build_assistant_message(
        key_sentences=rec["key_sentences"],
        reference_summary=rec["generated_summary"],
    )
    return {
        "messages": [
            {"role": "system",    "content": SYSTEM_PROMPT},
            {"role": "user",      "content": user_content},
            {"role": "assistant", "content": assistant_content},
        ],
        "style":            rec["style"],
        "origin_style":     rec["origin_style"],
        "origin_structure": rec["origin_structure"],
        "domain":           rec["domain"],
        "similarity":       rec.get("similarity", 0.0),
    }


# ──────────────────────────────────────────────
# 7. Schema Validation
# ──────────────────────────────────────────────

def validate_schema(path: str, expect_assistant: bool = True) -> bool:
    """Quick structural check on a saved JSONL file."""
    if not os.path.isfile(path):
        print(f"  ✗ NOT FOUND: {path}")
        return False
    ok = True
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= 3:
                break
            rec = json.loads(line)
            msgs = rec.get("messages", [])
            roles = [m["role"] for m in msgs]
            expected = ["system", "user", "assistant"] if expect_assistant else ["system", "user"]
            if roles != expected:
                print(f"  ✗ Row {i}: unexpected roles {roles}")
                ok = False
                continue
            if expect_assistant:
                asst = msgs[2]["content"]
                has_plan    = "<plan>"    in asst and "</plan>"    in asst
                has_summary = "<summary>" in asst and "</summary>" in asst
                if not (has_plan and has_summary):
                    print(f"  ✗ Row {i}: assistant missing <plan>/<summary> tags")
                    ok = False
    if ok:
        print(f"  ✓ {os.path.basename(path)}: schema valid")
    return ok


# ──────────────────────────────────────────────
# 8. Main Pipeline
# ──────────────────────────────────────────────

async def main():
    import argparse
    parser = argparse.ArgumentParser(description="SFT data synthesis for Vietnamese summarization")
    parser.add_argument("--dry-run",     action="store_true",
                        help="Cap at 2 records/style for a quick sanity check")
    parser.add_argument("--concurrency", type=int, default=30,
                        help="Number of concurrent API calls (default: 30)")
    parser.add_argument("--max-per-style", type=int, default=None,
                        help="Hard cap per style (default: None = process all)")
    args = parser.parse_args()

    max_per_style = 2 if args.dry_run else args.max_per_style
    test_per_style = 1 if args.dry_run else TEST_PER_STYLE
    concurrency    = 4 if args.dry_run else args.concurrency

    if args.dry_run:
        print("*** DRY RUN — 2 records/style, concurrency=4 ***\n")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ── Step 1: Load ──────────────────────────
    print("=" * 60)
    print("Step 1: Loading all source records from native domains")
    print("=" * 60)
    all_records = []
    for label, loader in [
        ("báo_chí (ViMs)",          load_vims),
        ("hành_chính (Legal)",      load_legal),
        ("khoa_học (Functional)",   lambda: load_functional("khoa học",   "khoa_học")),
        ("chính_luận (Functional)", lambda: load_functional("chính luận", "chính_luận")),
        ("mạng_xã_hội (Docx)",     load_social),
    ]:
        recs = loader()
        print(f"  {label:<32s}: {len(recs):>6d} records")
        all_records.extend(recs)
    print(f"  {'TOTAL':<32s}: {len(all_records):>6d} records")

    # ── Step 2: Truncate ──────────────────────
    print("\n" + "=" * 60)
    print("Step 2: Truncating source texts to 1024 tokens")
    print("=" * 60)
    for rec in all_records:
        rec["source_text"] = truncate_to_tokens(rec["source_text"], MAX_CONTEXT_TOKENS)

    # ── Step 3: Similarity model ─────────────
    print("\n" + "=" * 60)
    print("Step 3: Loading similarity model (faithfulness filter)")
    print("=" * 60)
    print("  Loading: paraphrase-multilingual-MiniLM-L12-v2")
    sim_model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

    # ── Step 4: Generation ───────────────────
    print("\n" + "=" * 60)
    print("Step 4: Qwen3-32B → <plan>/<summary> (1 source = 1 sample)")
    print("=" * 60)
    generated = await summarize_dataset(
        all_records, sim_model,
        concurrency=concurrency,
        max_per_style=max_per_style,
    )
    print(f"  Passed similarity filter: {len(generated)} / {len(all_records)} records")

    # ── Step 5: Format ────────────────────────
    print("\n" + "=" * 60)
    print("Step 5: Formatting into <plan>/<summary> TRL messages")
    print("=" * 60)
    formatted = [format_trl_messages(rec) for rec in generated]

    # ── Step 6: Split & Save ─────────────────
    print("\n" + "=" * 60)
    print("Step 6: Splitting and saving")
    print("=" * 60)
    random.seed(42)
    by_style: dict[str, list] = {s: [] for s in STYLES}
    for rec in formatted:
        by_style[rec["style"]].append(rec)

    train_set, test_set = [], []
    for style in STYLES:
        pool = by_style[style]
        random.shuffle(pool)
        test_set.extend(pool[:test_per_style])
        train_set.extend(pool[test_per_style:])

    random.shuffle(train_set)
    random.shuffle(test_set)

    train_path = os.path.join(OUTPUT_DIR, "sft_train.jsonl")
    test_path  = os.path.join(OUTPUT_DIR, "sft_test.jsonl")

    with open(train_path, "w", encoding="utf-8") as f:
        for rec in train_set:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with open(test_path, "w", encoding="utf-8") as f:
        for rec in test_set:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"  sft_train.jsonl: {len(train_set)} samples")
    print(f"  sft_test.jsonl:  {len(test_set)} samples")
    print("\n  Distribution:")
    for style in STYLES:
        c = sum(1 for r in train_set + test_set if r["style"] == style)
        print(f"    {style:>14s}: {c}")

    # ── Step 7: Validate ─────────────────────
    print("\n" + "=" * 60)
    print("Step 7: Schema validation")
    print("=" * 60)
    validate_schema(train_path, expect_assistant=True)
    validate_schema(test_path,  expect_assistant=True)

    print("\nDone.")


if __name__ == "__main__":
    asyncio.run(main())
