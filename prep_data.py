"""
Data synthesis and preprocessing pipeline for controllable Vietnamese text summarization.

Uses Qwen3.6-27B to generate summaries for 5 styles from their NATIVE domains:
  - báo_chí:      ViMs dataset
  - chính_luận:   functional_styles.jsonl
  - hành_chính:   legal_100_summarization.jsonl
  - khoa_học:     functional_styles.jsonl
  - mạng_xã_hội:  .docx files

Outputs HF TRL-formatted JSONL splits.
"""

import os
import re
import json
import glob
import random
import asyncio
from typing import Optional

from dotenv import load_dotenv
from tqdm.asyncio import tqdm as atqdm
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
OUTPUT_DIR   = os.path.join(os.path.dirname(__file__), "sft_v2")

BASE_URL   = os.getenv("API_BASE_URL", "https://mkp-api.fptcloud.jp")
API_KEY    = os.getenv("FPT_KEY")
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen3-32B")

print(f"Using API Key: {API_KEY[:8]}...")

MAX_CONTEXT_TOKENS = 1024
SIMILARITY_THRESHOLD = 0.60  # Lowered slightly since we are summarizing from scratch
SAMPLES_PER_STYLE = 400
TEST_PER_STYLE = 20

STYLES = [
    "báo_chí",       # journalism / news
    "mạng_xã_hội",   # social media / conversational
    "chính_luận",    # political commentary / editorial
    "khoa_học",      # scientific / academic
    "hành_chính",    # administrative / bureaucratic
]

client = AsyncOpenAI(api_key=API_KEY, base_url=BASE_URL)

# ──────────────────────────────────────────────
# 1. Dataset Loaders (Native Domains)
# ──────────────────────────────────────────────

def clean_text(text: str) -> str:
    """Normalize whitespace and strip."""
    if not text: return ""
    text = re.sub(r"\r\n", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def truncate_to_tokens(text: str, max_tokens: int = MAX_CONTEXT_TOKENS) -> str:
    """Truncate text to approximately max_tokens whitespace-delimited tokens."""
    tokens = text.split()
    if len(tokens) <= max_tokens:
        return text
    return " ".join(tokens[:max_tokens])


def load_vims() -> list[dict]:
    """Load news articles from ViMs dataset for báo_chí."""
    vims_dir = os.path.join(DATASET_ROOT, "ViMs-Dataset-master", "ViMs", "ViMs", "original")
    records = []
    if not os.path.isdir(vims_dir):
        return records

    txt_files = sorted(glob.glob(os.path.join(vims_dir, "Cluster_*", "original", "*.txt")))
    for fp in txt_files:
        with open(fp, encoding="utf-8", errors="replace") as f:
            raw = f.read()
        parts = re.split(r"Content:\r?\n", raw, maxsplit=1)
        if len(parts) > 1:
            content = parts[1].strip()
        else:
            lines = raw.splitlines()
            content = "\n".join(lines[6:]).strip()
        content = clean_text(content)
        if len(content) > 100:
            records.append({"source_text": content, "style": "báo_chí", "domain": "vims"})
    return records


def load_legal() -> list[dict]:
    """Load legal texts for hành_chính."""
    fpath = os.path.join(DATASET_ROOT, "legal_100_summarization.jsonl")
    records = []
    if not os.path.isfile(fpath): return records
    with open(fpath, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line.strip())
            content = clean_text(obj.get("content", ""))
            if len(content) > 100:
                records.append({"source_text": content, "style": "hành_chính", "domain": "legal"})
    return records


def load_functional(target_style: str, label_map: str) -> list[dict]:
    """Load from functional_styles.jsonl."""
    fpath = os.path.join(DATASET_ROOT, "functional_styles.jsonl")
    records = []
    if not os.path.isfile(fpath): return records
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
    """Load from .docx files for mạng_xã_hội."""
    dir_path = os.path.join(DATASET_ROOT, "raw_data", "DỮ LIỆU MẠNG XÃ HỘI")
    records = []
    if not os.path.isdir(dir_path): return records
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
# 2. LLM Summarization
# ──────────────────────────────────────────────

SYSTEM_PROMPT = """Bạn là chuyên gia ngôn ngữ tiếng Việt. Nhiệm vụ của bạn là đọc kỹ văn bản gốc và tóm tắt lại nội dung chính xác theo đúng phong cách yêu cầu.

Quy tắc:
1. Trung thực: Chỉ tóm tắt những thông tin có trong văn bản gốc, tuyệt đối không bịa đặt hay suy diễn thêm.
2. Phong cách: Hành văn phải chuẩn xác với phong cách được yêu cầu.
3. Độ dài: Tóm tắt súc tích, tóm lược được các ý chính trọng tâm.
4. Chỉ xuất ra bản tóm tắt, không giải thích hay bình luận thêm."""


def build_summarize_prompt(text: str, style: str) -> str:
    """Build user prompt for native style summarization."""
    style_name = style.replace("_", " ")
    return (
        f"Văn bản gốc:\n{text}\n\n"
        f"Yêu cầu: Hãy tóm tắt văn bản trên theo phong cách '{style_name}'."
    )


def strip_thinking(text: str) -> str:
    """Strip <think>...</think> blocks from Qwen3 model outputs."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


@retry(stop=stop_after_attempt(5), wait=wait_exponential(multiplier=1, min=2, max=30))
async def call_summarize_api(text: str, style: str) -> str:
    """Call the LLM to summarize the text into the target style."""
    response = await client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_summarize_prompt(text, style)},
        ],
        temperature=0.4,
        max_tokens=2048,
    )
    content = response.choices[0].message.content
    if content is None:
        return ""
    return strip_thinking(content)


# ──────────────────────────────────────────────
# 3. Cross-Encoder Filtering
# ──────────────────────────────────────────────

def load_similarity_model():
    print("Loading cross-encoder model: paraphrase-multilingual-MiniLM-L12-v2")
    return SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")


# ──────────────────────────────────────────────
# 4. Async Summarization Loop
# ──────────────────────────────────────────────

async def summarize_dataset(
    records: list[dict],
    sim_model: SentenceTransformer,
    concurrency: int = 30,
    target_per_style: int = SAMPLES_PER_STYLE,
) -> list[dict]:
    """
    Summarize native texts into their respective styles.
    """
    sem = asyncio.Semaphore(concurrency)
    results_by_style = {s: [] for s in STYLES}
    
    # Group records by style
    work_by_style = {s: [] for s in STYLES}
    for r in records:
        if r["style"] in work_by_style:
            work_by_style[r["style"]].append(r)
            
    # Shuffle
    for s in STYLES:
        random.shuffle(work_by_style[s])

    async def process_one(rec: dict) -> Optional[dict]:
        async with sem:
            try:
                summary = await call_summarize_api(rec["source_text"], rec["style"])
                if not summary.strip():
                    return None
                return {
                    "source_text": rec["source_text"],
                    "generated_summary": summary,
                    "style": rec["style"],
                    "domain": rec["domain"],
                }
            except Exception as e:
                print(f"  API error for style={rec['style']}: {e}")
                return None

    # Build queue
    work_queue = []
    # To balance requests, round-robin through styles
    max_len = max(len(v) for v in work_by_style.values())
    for i in range(max_len):
        for style in STYLES:
            if i < len(work_by_style[style]):
                work_queue.append(work_by_style[style][i])

    total_target = target_per_style * len(STYLES)
    batch_size = min(100, max(10, total_target))
    idx = 0
    pbar = tqdm(total=total_target, desc="Generating Summaries")

    while idx < len(work_queue):
        if all(len(results_by_style[s]) >= target_per_style for s in STYLES):
            break

        batch = []
        scan = 0
        while len(batch) < batch_size and (idx + scan) < len(work_queue):
            rec = work_queue[idx + scan]
            if len(results_by_style[rec["style"]]) < target_per_style:
                batch.append(rec)
            scan += 1
        idx += scan

        if not batch: break

        tasks = [process_one(rec) for rec in batch]
        outcomes = await asyncio.gather(*tasks)

        valid = [o for o in outcomes if o is not None]
        if not valid: continue

        # Filter by similarity between source_text and generated_summary
        src_texts = [v["source_text"] for v in valid]
        sum_texts = [v["generated_summary"] for v in valid]
        
        all_embeds = sim_model.encode(src_texts + sum_texts, convert_to_numpy=True, batch_size=64)
        n = len(valid)
        src_embeds = all_embeds[:n]
        sum_embeds = all_embeds[n:]

        for j, outcome in enumerate(valid):
            sim = float(sk_cosine([src_embeds[j]], [sum_embeds[j]])[0][0])
            style = outcome["style"]
            if sim < SIMILARITY_THRESHOLD:
                continue
            if len(results_by_style[style]) >= target_per_style:
                continue
            outcome["similarity"] = sim
            results_by_style[style].append(outcome)
            pbar.update(1)

    pbar.close()

    all_results = []
    for style in STYLES:
        all_results.extend(results_by_style[style])
    return all_results


# ──────────────────────────────────────────────
# 5. Format for HF TRL
# ──────────────────────────────────────────────

def format_trl_messages(rec: dict) -> dict:
    style_name = rec["style"].replace("_", " ")
    return {
        "messages": [
            {
                "role": "system",
                "content": (
                    f"Bạn là trợ lý tóm tắt văn bản tiếng Việt. "
                    f"Hãy tóm tắt văn bản sau theo phong cách: {style_name}."
                ),
            },
            {
                "role": "user",
                "content": rec["source_text"],
            },
            {
                "role": "assistant",
                "content": rec["generated_summary"],
            },
        ],
        "style": rec["style"],
        "domain": rec["domain"],
        "similarity": rec.get("similarity", 0.0),
    }


# ──────────────────────────────────────────────
# Main Pipeline
# ──────────────────────────────────────────────

async def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="Run with 2 samples/style")
    args = parser.parse_args()

    samples_per_style = 2 if args.dry_run else SAMPLES_PER_STYLE
    test_per_style = 1 if args.dry_run else TEST_PER_STYLE
    concurrency = 2 if args.dry_run else 30

    if args.dry_run:
        print("*** DRY RUN MODE — 2 samples/style ***\n")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 60)
    print("Step 1: Loading datasets from Native Domains")
    print("=" * 60)

    all_records = []
    
    # 1. Báo chí (ViMs)
    vims = load_vims()
    print(f"  báo_chí (ViMs):        {len(vims):>6d} records")
    all_records.extend(vims)
    
    # 2. Hành chính (Legal)
    legal = load_legal()
    print(f"  hành_chính (Legal):    {len(legal):>6d} records")
    all_records.extend(legal)
    
    # 3. Khoa học (Functional)
    sci = load_functional("khoa học", "khoa_học")
    print(f"  khoa_học (Functional): {len(sci):>6d} records")
    all_records.extend(sci)
    
    # 4. Chính luận (Functional)
    opi = load_functional("chính luận", "chính_luận")
    print(f"  chính_luận (Func):     {len(opi):>6d} records")
    all_records.extend(opi)
    
    # 5. Mạng xã hội (Docx)
    soc = load_social()
    print(f"  mạng_xã_hội (Docx):    {len(soc):>6d} records")
    all_records.extend(soc)

    print(f"  TOTAL:                 {len(all_records):>6d} records")

    print("\n" + "=" * 60)
    print("Step 2: Truncating to 1024 tokens")
    print("=" * 60)
    for rec in all_records:
        rec["source_text"] = truncate_to_tokens(rec["source_text"], MAX_CONTEXT_TOKENS)

    print("\n" + "=" * 60)
    print("Step 3: Loading similarity model")
    print("=" * 60)
    sim_model = load_similarity_model()

    print("\n" + "=" * 60)
    print("Step 4: Using Qwen3.6-27B to Summarize into Native Styles")
    print("=" * 60)
    
    generated = await summarize_dataset(
        all_records, sim_model,
        concurrency=concurrency,
        target_per_style=samples_per_style,
    )

    print("\n" + "=" * 60)
    print("Step 5: Splitting & Saving")
    print("=" * 60)

    formatted = [format_trl_messages(rec) for rec in generated]

    random.seed(42)
    test_set, train_set = [], []
    by_style = {s: [] for s in STYLES}
    for rec in formatted:
        by_style[rec["style"]].append(rec)

    for style in STYLES:
        pool = by_style[style]
        random.shuffle(pool)
        test_set.extend(pool[:test_per_style])
        train_set.extend(pool[test_per_style:])

    random.shuffle(train_set)
    random.shuffle(test_set)

    with open(os.path.join(OUTPUT_DIR, "sft_train.jsonl"), "w", encoding="utf-8") as f:
        for rec in train_set: f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with open(os.path.join(OUTPUT_DIR, "sft_test.jsonl"), "w", encoding="utf-8") as f:
        for rec in test_set: f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"  sft_train.jsonl: {len(train_set)} samples")
    print(f"  sft_test.jsonl:  {len(test_set)} samples")
    
    print("\n  Distribution:")
    for style in STYLES:
        c = sum(1 for r in train_set+test_set if r["style"] == style)
        print(f"    {style:>12s}: {c}")

    print("\nDone.")

if __name__ == "__main__":
    asyncio.run(main())
