"""
Data synthesis and preprocessing pipeline for controllable Vietnamese text summarization.

Loads 6 raw datasets, normalizes them, uses Qwen2.5-32B-Instruct to rewrite
summaries into 5 balanced target styles, filters with a cross-encoder, and
outputs HF TRL-formatted JSONL splits.
"""

import os
import re
import json
import glob
import random
import asyncio
from typing import Optional

import pandas as pd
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
OUTPUT_DIR   = os.path.join(os.path.dirname(__file__), "sft_style_data")

BASE_URL   = os.getenv("API_BASE_URL", "https://mkp-api.fptcloud.com")
API_KEY    = os.getenv("FPT_KEY")
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen3-32B")

MAX_CONTEXT_TOKENS = 1024
SIMILARITY_THRESHOLD = 0.75
SAMPLES_PER_STYLE = 400
TEST_PER_STYLE = 20

STYLES = [
    "báo chí",       # journalism / news
    "sinh hoạt",     # everyday / conversational
    "chính luận",    # political commentary / editorial
    "khoa học",      # scientific / academic
    "hành chính",    # administrative / bureaucratic
]

client = AsyncOpenAI(api_key=API_KEY, base_url=BASE_URL)

# ──────────────────────────────────────────────
# 1. Dataset Loaders
# ──────────────────────────────────────────────

def desegment(text: str) -> str:
    """Remove VnCoreNLP-style word segmentation (replace _ with space)."""
    if not isinstance(text, str):
        return ""
    return text.replace("_", " ")


def load_vietnews(max_per_split: Optional[int] = None) -> list[dict]:
    """Load Vietnews .txt.seg files from all splits, de-segmenting text."""
    base = os.path.join(DATASET_ROOT, "vietnews-master", "data")
    records = []
    for split in ["train_tokenized", "val_tokenized", "test_tokenized"]:
        split_dir = os.path.join(base, split)
        if not os.path.isdir(split_dir):
            continue
        files = glob.glob(os.path.join(split_dir, "*.txt.seg"))
        if max_per_split:
            files = files[:max_per_split]
        for fp in files:
            with open(fp, "r", encoding="utf-8") as f:
                lines = f.read().splitlines()
            if len(lines) >= 3:
                summary = desegment(lines[2])
                body = desegment(" ".join(lines[4:]))
                if body.strip() and summary.strip():
                    records.append({
                        "source_text": body,
                        "target_text": summary,
                        "domain": "vietnews",
                    })
    return records


def load_vims() -> list[dict]:
    """Load ViMs multi-document summarization clusters."""
    vims_root = os.path.join(
        DATASET_ROOT, "ViMs-Dataset-master", "ViMs", "ViMs"
    )
    original_dir = os.path.join(vims_root, "original")
    summary_dir = os.path.join(vims_root, "summary")
    records = []

    for cluster_name in sorted(os.listdir(original_dir)):
        cluster_orig = os.path.join(original_dir, cluster_name, "original")
        cluster_summ = os.path.join(summary_dir, cluster_name)
        if not os.path.isdir(cluster_orig) or not os.path.isdir(cluster_summ):
            continue

        # Concatenate all source articles in cluster
        articles = []
        for txt_file in sorted(glob.glob(os.path.join(cluster_orig, "*.txt"))):
            with open(txt_file, "r", encoding="utf-8") as f:
                content = f.read()
            # Extract body after "Content:" line
            parts = re.split(r"Content:\s*\n", content, maxsplit=1)
            if len(parts) == 2:
                articles.append(parts[1].strip())
            else:
                articles.append(content.strip())
        source = " ".join(articles)

        # Use first gold summary
        gold_files = sorted(glob.glob(os.path.join(cluster_summ, "*.gold.txt")))
        if not gold_files:
            continue
        with open(gold_files[0], "r", encoding="utf-8") as f:
            summary = f.read().strip()

        if source.strip() and summary.strip():
            records.append({
                "source_text": source,
                "target_text": summary,
                "domain": "vims",
            })
    return records


def load_vlsp() -> list[dict]:
    """Load VLSP 2022 AbMuSu dataset from JSONL files."""
    vlsp_dir = os.path.join(DATASET_ROOT, "vlsp")
    records = []
    for fname in ["train.label.jsonl", "val.label.jsonl"]:
        fpath = os.path.join(vlsp_dir, fname)
        if not os.path.isfile(fpath):
            continue
        with open(fpath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                # text is list of documents, each a list of sentences
                all_sents = []
                for doc in obj.get("text", []):
                    all_sents.extend(doc)
                source = " ".join(all_sents)
                summary_sents = obj.get("summary", [])
                if not summary_sents:
                    # test split has no summary — skip
                    continue
                summary = " ".join(summary_sents)
                if source.strip() and summary.strip():
                    records.append({
                        "source_text": source,
                        "target_text": summary,
                        "domain": "vlsp",
                    })
    return records


def load_wikilingua() -> list[dict]:
    """Load WikiLingua Vietnamese dataset from JSON-lines files."""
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
                target = " ".join(obj.get("tgt", []))
                if source.strip() and target.strip():
                    records.append({
                        "source_text": source,
                        "target_text": target,
                        "domain": "wikilingua",
                    })
    return records


def load_legal() -> list[dict]:
    """Load legal summarization JSONL (content/summary fields)."""
    fpath = os.path.join(DATASET_ROOT, "legal_100_summarization.jsonl")
    records = []
    with open(fpath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            source = obj.get("content", "")
            target = obj.get("summary", "")
            if source.strip() and target.strip():
                records.append({
                    "source_text": source,
                    "target_text": target,
                    "domain": "legal",
                })
    return records


def load_medical() -> list[dict]:
    """Load medical summarization JSONL (document/summary fields)."""
    fpath = os.path.join(DATASET_ROOT, "medical_clean_150.jsonl")
    records = []
    with open(fpath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            source = obj.get("document", "")
            target = obj.get("summary", "")
            if source.strip() and target.strip():
                records.append({
                    "source_text": source,
                    "target_text": target,
                    "domain": "medical",
                })
    return records


# ──────────────────────────────────────────────
# 2. Truncation
# ──────────────────────────────────────────────

def truncate_to_tokens(text: str, max_tokens: int = MAX_CONTEXT_TOKENS) -> str:
    """Truncate text to approximately max_tokens whitespace-delimited tokens."""
    tokens = text.split()
    if len(tokens) <= max_tokens:
        return text
    return " ".join(tokens[:max_tokens])


# ──────────────────────────────────────────────
# 3. LLM Style Rewriting
# ──────────────────────────────────────────────

SYSTEM_PROMPT = """Bạn là biên tập viên ngôn ngữ tiếng Việt chuyên nghiệp. Nhiệm vụ của bạn là viết lại bản tóm tắt theo đúng phong cách yêu cầu.

Quy tắc:
1. Trung thực: Không thêm thông tin mới, không bịa đặt. Giữ nguyên các thực thể chính.
2. Phong cách: Chuyển đổi giọng văn cho phù hợp với phong cách được yêu cầu.
3. Độ dài: Giữ nguyên số từ xấp xỉ bản gốc.
4. Chỉ xuất ra bản tóm tắt đã viết lại, không giải thích thêm."""


def build_rewrite_prompt(summary: str, style: str) -> str:
    """Build user prompt for style rewriting."""
    return (
        f"Bản tóm tắt gốc:\n{summary}\n\n"
        f"Phong cách yêu cầu: {style}\n\n"
        f"Hãy viết lại bản tóm tắt trên theo đúng phong cách '{style}'."
    )


def strip_thinking(text: str) -> str:
    """Strip <think>...</think> blocks from Qwen3 model outputs."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


@retry(stop=stop_after_attempt(5), wait=wait_exponential(multiplier=1, min=2, max=30))
async def call_rewrite_api(summary: str, style: str) -> str:
    """Call the teacher LLM to rewrite a summary into the target style."""
    response = await client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_rewrite_prompt(summary, style)},
        ],
        temperature=0.4,
        max_tokens=2048,
    )
    content = response.choices[0].message.content
    if content is None:
        return ""
    return strip_thinking(content)


# ──────────────────────────────────────────────
# 4. Cross-Encoder Filtering
# ──────────────────────────────────────────────

def load_similarity_model():
    """Load the paraphrase-multilingual-MiniLM-L12-v2 model for filtering."""
    print("Loading cross-encoder model: paraphrase-multilingual-MiniLM-L12-v2")
    model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    return model


def compute_similarity(model: SentenceTransformer, text_a: str, text_b: str) -> float:
    """Compute cosine similarity between two texts using the sentence-transformer."""
    embeddings = model.encode([text_a, text_b], convert_to_numpy=True)
    sim = sk_cosine([embeddings[0]], [embeddings[1]])[0][0]
    return float(sim)


# ──────────────────────────────────────────────
# 5. Async Rewriting Loop
# ──────────────────────────────────────────────

async def rewrite_with_balance(
    pool: list[dict],
    sim_model: SentenceTransformer,
    concurrency: int = 30,
    target_per_style: int = SAMPLES_PER_STYLE,
) -> list[dict]:
    """
    Rewrite summaries into 5 styles, aiming for target_per_style per style.
    Filters out pairs with similarity < SIMILARITY_THRESHOLD.
    Uses batch similarity computation for efficiency.
    """
    sem = asyncio.Semaphore(concurrency)
    results_by_style = {s: [] for s in STYLES}
    total_target = target_per_style * len(STYLES)

    # 1. Group pool by domain to balance them
    pools_by_domain = {}
    for rec in pool:
        d = rec.get("domain", "unknown")
        if d not in pools_by_domain:
            pools_by_domain[d] = []
        pools_by_domain[d].append(rec)

    domains = list(pools_by_domain.keys())
    random.seed(42)
    for d in domains:
        random.shuffle(pools_by_domain[d])

    # 2. Build a work queue balanced across styles AND domains
    work_queue = []
    domain_idx = {d: 0 for d in domains}
    
    # We create enough items to handle rejections (e.g., 5x target)
    for style in STYLES:
        for i in range(target_per_style * 5):
            domain = domains[i % len(domains)]
            d_pool = pools_by_domain[domain]
            idx = domain_idx[domain]
            
            rec = d_pool[idx % len(d_pool)]
            domain_idx[domain] += 1
            
            work_queue.append((rec, style))
            
    random.shuffle(work_queue)

    async def process_one(rec: dict, style: str) -> Optional[dict]:
        async with sem:
            try:
                rewritten = await call_rewrite_api(rec["target_text"], style)
                if not rewritten.strip():
                    return None
                return {
                    "source_text": rec["source_text"],
                    "original_summary": rec["target_text"],
                    "rewritten_summary": rewritten,
                    "style": style,
                    "domain": rec["domain"],
                }
            except Exception as e:
                print(f"  API error for style={style}: {e}")
                return None

    batch_size = 100
    idx = 0
    pbar = tqdm(total=total_target, desc="Rewriting summaries")

    while idx < len(work_queue):
        all_done = all(
            len(results_by_style[s]) >= target_per_style for s in STYLES
        )
        if all_done:
            break

        # Build next batch, skipping styles that are already full
        batch = []
        scan = 0
        while len(batch) < batch_size and (idx + scan) < len(work_queue):
            rec, style = work_queue[idx + scan]
            if len(results_by_style[style]) < target_per_style:
                batch.append((rec, style))
            scan += 1
        idx += scan

        if not batch:
            break

        # Fire off the batch
        tasks = [process_one(rec, style) for rec, style in batch]
        outcomes = await asyncio.gather(*tasks)

        # Collect successful outcomes for batch similarity
        valid = [(i, o) for i, o in enumerate(outcomes) if o is not None]
        if not valid:
            continue

        # Batch encode for similarity: compare original_summary vs rewritten_summary
        orig_texts = [o["original_summary"] for _, o in valid]
        rewritten_texts = [o["rewritten_summary"] for _, o in valid]
        all_texts = orig_texts + rewritten_texts
        all_embeds = sim_model.encode(all_texts, convert_to_numpy=True, batch_size=64)
        n = len(valid)
        src_embeds = all_embeds[:n]
        rew_embeds = all_embeds[n:]

        # Compute pairwise cosine similarity (only diagonal pairs)
        for j, (_, outcome) in enumerate(valid):
            sim = float(sk_cosine([src_embeds[j]], [rew_embeds[j]])[0][0])
            style = outcome["style"]
            if sim < SIMILARITY_THRESHOLD:
                continue
            if len(results_by_style[style]) >= target_per_style:
                continue
            outcome["similarity"] = sim
            results_by_style[style].append(outcome)
            pbar.update(1)

    pbar.close()

    # Flatten
    all_results = []
    for style in STYLES:
        all_results.extend(results_by_style[style])

    return all_results


# ──────────────────────────────────────────────
# 6. Format for HF TRL (conversational messages)
# ──────────────────────────────────────────────

def format_trl_messages(rec: dict) -> dict:
    """
    Format a record into the HF TRL conversational messages structure.
    System prompt includes the style instruction.
    """
    style = rec["style"]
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
                "content": rec["source_text"],
            },
            {
                "role": "assistant",
                "content": rec["rewritten_summary"],
            },
        ],
        "style": style,
        "domain": rec["domain"],
        "similarity": rec.get("similarity", 0.0),
    }


# ──────────────────────────────────────────────
# 7. Main Pipeline
# ──────────────────────────────────────────────

async def main():
    import argparse
    parser = argparse.ArgumentParser(description="Data synthesis pipeline for controllable Vietnamese summarization")
    parser.add_argument("--dry-run", action="store_true",
                        help="Run with tiny targets (2 samples/style) for quick validation")
    args = parser.parse_args()

    # Override targets in dry-run mode
    samples_per_style = 2 if args.dry_run else SAMPLES_PER_STYLE
    test_per_style = 1 if args.dry_run else TEST_PER_STYLE
    vn_max_per_split = 10 if args.dry_run else 500
    concurrency = 5 if args.dry_run else 30

    if args.dry_run:
        print("*** DRY RUN MODE — 2 samples/style, 10 total ***\n")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ── Step 1: Load all 6 datasets ──
    print("=" * 60)
    print("Step 1: Loading datasets")
    print("=" * 60)

    loaders = {
        "vietnews":  lambda: load_vietnews(max_per_split=vn_max_per_split),
        "vims":      load_vims,
        "vlsp":      load_vlsp,
        "wikilingua": load_wikilingua,
        "legal":     load_legal,
        "medical":   load_medical,
    }

    all_records = []
    for name, loader in loaders.items():
        recs = loader()
        print(f"  {name:>12s}: {len(recs):>6d} records")
        all_records.extend(recs)

    print(f"  {'TOTAL':>12s}: {len(all_records):>6d} records")

    # ── Step 2: Truncate source documents to 1024 tokens ──
    print("\n" + "=" * 60)
    print("Step 2: Truncating source documents to 1024 tokens")
    print("=" * 60)

    for rec in all_records:
        rec["source_text"] = truncate_to_tokens(rec["source_text"], MAX_CONTEXT_TOKENS)

    src_lengths = [len(r["source_text"].split()) for r in all_records]
    print(f"  Source token stats after truncation:")
    print(f"    min={min(src_lengths)}, max={max(src_lengths)}, "
          f"mean={sum(src_lengths)/len(src_lengths):.0f}")

    # ── Step 3: Load similarity model ──
    print("\n" + "=" * 60)
    print("Step 3: Loading similarity model")
    print("=" * 60)

    sim_model = load_similarity_model()

    # ── Step 4: Rewrite summaries into 5 styles (balanced) ──
    print("\n" + "=" * 60)
    print("Step 4: Rewriting summaries into 5 target styles")
    print("=" * 60)
    print(f"  Target: {samples_per_style} samples × {len(STYLES)} styles = "
          f"{samples_per_style * len(STYLES)} total")
    print(f"  Styles: {', '.join(STYLES)}")
    print(f"  Similarity threshold: {SIMILARITY_THRESHOLD}")

    rewritten = await rewrite_with_balance(
        all_records, sim_model,
        concurrency=concurrency,
        target_per_style=samples_per_style,
    )

    print(f"\n  Total rewritten samples: {len(rewritten)}")
    style_counts = {}
    for rec in rewritten:
        style_counts[rec["style"]] = style_counts.get(rec["style"], 0) + 1
    for style in STYLES:
        print(f"    {style:>12s}: {style_counts.get(style, 0)}")

    # ── Step 5: Format for HF TRL ──
    print("\n" + "=" * 60)
    print("Step 5: Formatting for HF TRL")
    print("=" * 60)

    formatted = [format_trl_messages(rec) for rec in rewritten]

    # ── Step 6: Split into train / test ──
    print("\n" + "=" * 60)
    print("Step 6: Splitting into train and test")
    print("=" * 60)

    random.seed(42)
    test_set = []
    train_set = []

    # Reserve exactly test_per_style per style for test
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

    train_path = os.path.join(OUTPUT_DIR, "sft_train.jsonl")
    test_path = os.path.join(OUTPUT_DIR, "sft_test_gold.jsonl")

    with open(train_path, "w", encoding="utf-8") as f:
        for rec in train_set:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with open(test_path, "w", encoding="utf-8") as f:
        for rec in test_set:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"  sft_train.jsonl:     {len(train_set)} samples")
    print(f"  sft_test_gold.jsonl: {len(test_set)} samples")

    # ── Step 7: Final class distribution ──
    print("\n" + "=" * 60)
    print("Final Class Distribution")
    print("=" * 60)

    print("\n  TRAIN SET:")
    train_dist = {}
    for rec in train_set:
        train_dist[rec["style"]] = train_dist.get(rec["style"], 0) + 1
    for style in STYLES:
        print(f"    {style:>12s}: {train_dist.get(style, 0)}")
    print(f"    {'TOTAL':>12s}: {sum(train_dist.values())}")

    print("\n  TEST SET:")
    test_dist = {}
    for rec in test_set:
        test_dist[rec["style"]] = test_dist.get(rec["style"], 0) + 1
    for style in STYLES:
        print(f"    {style:>12s}: {test_dist.get(style, 0)}")
    print(f"    {'TOTAL':>12s}: {sum(test_dist.values())}")

    print(f"\n  Files saved to: {OUTPUT_DIR}/")
    print("Done.")


if __name__ == "__main__":
    asyncio.run(main())

