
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

# ──────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────

# Repo root is 3 levels up from src/data/.vietnamese/
_REPO_ROOT   = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
DATASET_ROOT = os.path.join(_REPO_ROOT, "dataset", ".vietnamese")
OUTPUT_DIR   = os.path.join(_REPO_ROOT, "dataset", ".vietnamese", "master_data")
OUTPUT_FILE  = os.path.join(OUTPUT_DIR, "master_dataset.jsonl")

BASE_URL   = os.getenv("API_BASE_URL", "https://mkp-api.fptcloud.jp")
API_KEY    = os.getenv("FPT_KEY")
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen3-32B")

print(f"Using API Key: {API_KEY[:8]}..." if API_KEY else "WARNING: No API key found!")

MAX_CONTEXT_TOKENS   = 1024
SIMILARITY_THRESHOLD = 0.60
TEST_PER_STYLE       = 20

# Internal style keys
STYLES = [
    "báo_chí",
    "chính_luận",
    "khoa_học",
    "hành_chính",
    "sinh_hoạt",
]

# internal key → display name
STYLE_DISPLAY = {
    "báo_chí":    "Báo chí",
    "chính_luận": "Chính luận",
    "khoa_học":   "Khoa học",
    "hành_chính": "Hành chính",
    "sinh_hoạt":  "Sinh hoạt",
}

# Oracle display name → internal key  (reverse of STYLE_DISPLAY)
ORACLE_TO_KEY = {v: k for k, v in STYLE_DISPLAY.items()}

# Style → target structure sequence (pipe-separated for JSON field)
STYLE_STRUCTURE = {
    "báo_chí":    "Tiêu điểm | Bối cảnh | Chi tiết",
    "chính_luận": "Luận điểm | Luận cứ | Luận kết",
    "khoa_học":   "Vấn đề | Phân tích | Kết luận",
    "hành_chính": "Căn cứ | Quyết nghị | Thi hành",
    "sinh_hoạt":  "Tình huống | Diễn biến | Hệ quả",
}

client = AsyncOpenAI(api_key=API_KEY, base_url=BASE_URL)

# ── 1. Dataset Loaders ────────────────────────────────────────────────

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
            # ViMs has no human abstractive reference
            records.append({"source_text": content, "style_key": "báo_chí", "domain": "vims",
                            "human_reference": None})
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
            human_ref = clean_text(obj.get("summary", "")) or None
            if len(content) > 100:
                records.append({"source_text": content, "style_key": "hành_chính", "domain": "legal",
                                "human_reference": human_ref})
    return records


def load_functional(target_style: str, style_key: str) -> list[dict]:
    # functional_styles.jsonl contains raw text only — no human summaries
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
                    records.append({"source_text": content, "style_key": style_key,
                                    "domain": "functional", "human_reference": None})
    return records


def load_social() -> list[dict]:
    """Load social media texts → mapped to 'sinh_hoạt' for this pipeline."""
    dir_path = os.path.join(DATASET_ROOT, "raw_data", "DỮ LIỆU MẠNG XÃ HỘI")
    records = []
    if not os.path.isdir(dir_path):
        return records
    try:
        from docx import Document
    except ImportError:
        print("  WARNING: python-docx not installed. Skipping social media data.")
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
                # Raw social media docs — no human summary available
                records.append({"source_text": content, "style_key": "sinh_hoạt",
                                "domain": "docx", "human_reference": None})
        except Exception:
            pass
    return records


def load_vlsp() -> list[dict]:
    """Load VLSP 2022 AbMuSu — multi-document news with human extractive labels.

    Each record has a list-of-articles (``text``) and a list of summary
    sentences (``summary``).  We concatenate the first article as source_text
    and join the summary sentences as the human reference.
    """
    vlsp_dir = os.path.join(DATASET_ROOT, "vlsp")
    records: list[dict] = []
    if not os.path.isdir(vlsp_dir):
        return records
    for fname in ("train.label.jsonl", "val.label.jsonl", "test.label.jsonl"):
        fpath = os.path.join(vlsp_dir, fname)
        if not os.path.isfile(fpath):
            continue
        with open(fpath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                # text / summary are stored as Python-repr strings of lists
                try:
                    articles = json.loads(obj["text"])
                except (json.JSONDecodeError, KeyError):
                    continue
                try:
                    summary_sents = json.loads(obj["summary"])
                except (json.JSONDecodeError, KeyError):
                    summary_sents = []

                # Flatten articles → source text (first article or all joined)
                if not articles:
                    continue
                if isinstance(articles[0], list):
                    # list[list[str]] → join all sentences of first article
                    source = " ".join(articles[0])
                else:
                    source = " ".join(articles)
                source = clean_text(source)
                if len(source) < 100:
                    continue

                human_ref = clean_text(" ".join(summary_sents)) if summary_sents else None
                records.append({
                    "source_text":     source,
                    "style_key":       "báo_chí",
                    "domain":          "vlsp",
                    "human_reference": human_ref,
                })
    return records


def load_medical() -> list[dict]:
    """Load medical_clean_150.jsonl — clinical docs with LLM-generated human summaries."""
    fpath = os.path.join(DATASET_ROOT, "medical_clean_150.jsonl")
    records: list[dict] = []
    if not os.path.isfile(fpath):
        return records
    with open(fpath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            content   = clean_text(obj.get("document", ""))
            human_ref = clean_text(obj.get("summary", "")) or None
            if len(content) > 100:
                records.append({
                    "source_text":     content,
                    "style_key":       "khoa_học",   # closest functional style for clinical text
                    "domain":          "medical",
                    "human_reference": human_ref,
                })
    return records


# ── 2. Prompt Construction ────────────────────────────────────────────

SYSTEM_MESSAGE = (
    "Bạn là một chuyên gia ngôn ngữ học tiếng Việt. "
    "Nhiệm vụ của bạn là chuyển đổi văn bản gốc thành cặp dữ liệu huấn luyện SFT kiểm soát cấu trúc."
)

USER_TEMPLATE = """\
Hãy xử lý văn bản gốc theo các bước sau:
1. Xác định văn phong của văn bản (chọn 1 trong 5: Báo chí, Chính luận, Khoa học, Hành chính, Sinh hoạt).
2. Trích xuất văn bản thành 2-3 câu then chốt (Key Sentences) phản ánh chính xác nội dung cốt lõi nhất để đưa vào thẻ <plan>.
3. Viết một bản tóm tắt trừu tượng (Abstractive Summary) đặt trong thẻ <summary>. Bản tóm tắt bắt buộc phải phân tách rõ ràng bằng các nhãn cấu trúc tương ứng với văn phong đó.

Quy ước cấu trúc bắt buộc:
- Báo chí: [Tiêu điểm] -> [Bối cảnh] -> [Chi tiết]
- Chính luận: [Luận điểm] -> [Luận cứ] -> [Luận kết]
- Khoa học: [Vấn đề] -> [Phân tích] -> [Kết luận]
- Hành chính: [Căn cứ] -> [Quyết nghị] -> [Thi hành]
- Sinh hoạt: [Tình huống] -> [Diễn biến] -> [Hệ quả]

Hãy xuất kết quả ĐÚNG định dạng JSON sau (không kèm markdown, không giải thích ngoài lề):
{{
  "origin_style": "Tên văn phong",
  "target_structure": "Nhãn 1 | Nhãn 2 | Nhãn 3",
  "key_sentences": "<plan>\\n1. [Câu 1]\\n2. [Câu 2]\\n</plan>",
  "abstractive_summary": "<summary>\\n[Nhãn 1]: [Nội dung]\\n[Nhãn 2]: [Nội dung]\\n[Nhãn 3]: [Nội dung]\\n</summary>"
}}

Văn bản gốc:
{raw_text}"""


def build_user_message(raw_text: str) -> str:
    return USER_TEMPLATE.format(raw_text=raw_text)


# ── 3. API Call + JSON Parsing ────────────────────────────────────────

def strip_thinking(text: str) -> str:
    """Remove Qwen3 <think>...</think> chain-of-thought blocks."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def strip_markdown_fence(text: str) -> str:
    """Strip ```json ... ``` fences that the model sometimes adds."""
    text = re.sub(r"^```(?:json)?\s*", "", text.strip(), flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def parse_oracle_response(raw: str) -> Optional[dict]:
    """Parse the JSON emitted by the Oracle."""
    clean = strip_markdown_fence(raw)
    try:
        obj = json.loads(clean)
    except json.JSONDecodeError:
        # Attempt lenient extraction if model added surrounding text
        match = re.search(r"\{.*\}", clean, re.DOTALL)
        if not match:
            return None
        try:
            obj = json.loads(match.group())
        except json.JSONDecodeError:
            return None

    required = ["origin_style", "target_structure", "key_sentences", "abstractive_summary"]
    if not all(k in obj and obj[k] for k in required):
        return None

    # Validate structural tags exist
    if "<plan>" not in obj["key_sentences"] or "<summary>" not in obj["abstractive_summary"]:
        return None

    return obj


@retry(stop=stop_after_attempt(5), wait=wait_exponential(multiplier=1, min=2, max=30))
async def call_oracle(user_message: str) -> str:
    """Single Qwen3-32B call. Returns raw model text."""
    response = await client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": SYSTEM_MESSAGE},
            {"role": "user",   "content": user_message},
        ],
        temperature=0.3,
        max_tokens=1536,
    )
    raw = response.choices[0].message.content or ""
    return strip_thinking(raw)


# ── 4. Per-Record Processing ──────────────────────────────────────────

async def process_record(rec: dict, sem: asyncio.Semaphore) -> Optional[dict]:
    """Full pipeline for a single record. Returns None on failure.

    abstract_output priority:
      1. Human reference (from the source dataset) — preferred, highest quality.
      2. Oracle abstractive summary — fallback when no human reference exists.
    """
    async with sem:
        try:
            user_msg = build_user_message(rec["source_text"])
            raw_output = await call_oracle(user_msg)
            parsed = parse_oracle_response(raw_output)

            if parsed is None:
                return None

            style_key     = rec["style_key"]   # ground truth from source dataset — never override
            origin_style  = parsed["origin_style"]
            target_struct = parsed["target_structure"]
            key_sentences = parsed["key_sentences"].strip()
            abst_summary  = parsed["abstractive_summary"].strip()

            # ── Oracle style vs loader label ────────────────────────────────
            oracle_key     = ORACLE_TO_KEY.get(origin_style)
            style_mismatch = oracle_key is not None and oracle_key != style_key

            # ── Ground-truth display fields ────────────────────────────
            gt_style_display = STYLE_DISPLAY.get(style_key, origin_style)
            gt_structure     = STYLE_STRUCTURE.get(style_key, target_struct)

            # ── Extract-stage training pair ────────────────────────────
            extract_input  = rec["source_text"]
            extract_output = key_sentences

            # ── Abstract-stage training pair ───────────────────────────
            abstract_input = (
                f"[Văn phong: {gt_style_display}]\n"
                f"[Cấu trúc: {gt_structure}]\n\n"
                f"{key_sentences}\n\n"
                f"Văn bản gốc:\n{rec['source_text']}"
            )

            # Prefer human reference when available; fall back to Oracle output.
            human_ref = rec.get("human_reference") or ""
            abstract_output = human_ref if human_ref else abst_summary
            has_human_ref   = bool(human_ref)

            return {
                # ── Core fields ────────────────────────────────────────
                "source_text":         rec["source_text"],
                "origin_style":        gt_style_display,
                "style_key":           style_key,
                "domain":              rec["domain"],
                "target_structure":    gt_structure,
                # Oracle detection — informational only
                "oracle_style":        origin_style,
                "oracle_structure":    target_struct,
                "style_mismatch":      style_mismatch,
                "key_sentences":       key_sentences,
                "abstractive_summary": abst_summary,
                # similarity will be filled after batch encoding
                "similarity":          0.0,

                # ── Extract-finetune split ─────────────────────────────
                "extract_input":       extract_input,
                "extract_output":      extract_output,

                # ── Abstractive-finetune split ─────────────────────────
                # abstract_output = human ref if available, else Oracle summary
                "abstract_input":      abstract_input,
                "abstract_output":     abstract_output,
                "has_human_ref":       has_human_ref,
            }

        except Exception as e:
            print(f"  [ERROR] style={rec['style_key']} domain={rec['domain']}: {e}")
            return None


# ── 5. Async Generation Loop ──────────────────────────────────────────

async def generate_master(
    records: list[dict],
    sim_model: SentenceTransformer,
    concurrency: int = 30,
    max_per_style: Optional[int] = None,
) -> list[dict]:
    """Core generation loop with similarity filter."""
    sem = asyncio.Semaphore(concurrency)
    random.shuffle(records)

    # Optional per-style cap
    if max_per_style is not None:
        count_by_style: dict[str, int] = {s: 0 for s in STYLES}
        filtered: list[dict] = []
        for r in records:
            key = r["style_key"]
            if count_by_style.get(key, 0) < max_per_style:
                filtered.append(r)
                count_by_style[key] = count_by_style.get(key, 0) + 1
        records = filtered

    pbar   = tqdm(total=len(records), desc="Oracle → master records")
    results: list[dict] = []
    BATCH  = 60

    for i in range(0, len(records), BATCH):
        batch    = records[i : i + BATCH]
        outcomes = await asyncio.gather(*[process_record(r, sem) for r in batch])
        valid    = [o for o in outcomes if o is not None]

        if valid:
            # Faithfulness: source_text vs abstractive_summary
            src_texts = [v["source_text"]         for v in valid]
            sum_texts = [v["abstractive_summary"]  for v in valid]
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


# ── 6. Schema Validation ──────────────────────────────────────────────

REQUIRED_FIELDS = [
    "source_text", "origin_style", "style_key", "domain",
    "target_structure", "key_sentences", "abstractive_summary", "similarity",
    "extract_input", "extract_output", "abstract_input", "abstract_output",
]


def validate_master(path: str, n_check: int = 3) -> bool:
    """Quick structural check on saved master JSONL."""
    if not os.path.isfile(path):
        print(f"  ✗ NOT FOUND: {path}")
        return False
    ok = True
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= n_check:
                break
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                print(f"  ✗ Row {i}: invalid JSON")
                ok = False
                continue
            for field in REQUIRED_FIELDS:
                if field not in rec:
                    print(f"  ✗ Row {i}: missing field '{field}'")
                    ok = False
            # tag checks
            if "<plan>" not in rec.get("key_sentences", ""):
                print(f"  ✗ Row {i}: key_sentences missing <plan> tag")
                ok = False
            if "<summary>" not in rec.get("abstractive_summary", ""):
                print(f"  ✗ Row {i}: abstractive_summary missing <summary> tag")
                ok = False
    if ok:
        print(f"  ✓ {os.path.basename(path)}: schema valid")
    return ok


# ── 7. Main ───────────────────────────────────────────────────────────

async def main():
    import argparse
    parser = argparse.ArgumentParser(
        description="Generate master_dataset.jsonl via Qwen3-32B Oracle Teacher"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Process only 1 sample for local testing"
    )
    parser.add_argument(
        "--concurrency", type=int, default=30,
        help="Concurrent API calls (default: 30)"
    )
    parser.add_argument(
        "--max-per-style", type=int, default=None,
        help="Hard cap per style (default: None = process all)"
    )
    args = parser.parse_args()

    max_per_style = 1 if args.dry_run else args.max_per_style
    concurrency   = 1 if args.dry_run else args.concurrency

    if args.dry_run:
        print("=" * 60)
        print("*** DRY RUN — 1 sample only (local test) ***")
        print("=" * 60)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ── Step 1: Load ─────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Step 1: Loading source records")
    print("=" * 60)
    all_records: list[dict] = []
    loaders = [
        ("báo_chí    (ViMs)",          load_vims),
        ("báo_chí    (VLSP 2022)",      load_vlsp),
        ("hành_chính (Legal)",          load_legal),
        ("khoa_học   (Functional)",     lambda: load_functional("khoa học",   "khoa_học")),
        ("khoa_học   (Medical)",        load_medical),
        ("chính_luận (Functional)",     lambda: load_functional("chính luận", "chính_luận")),
        ("sinh_hoạt  (Social/Docx)",    load_social),
    ]
    for label, loader in loaders:
        recs = loader()
        print(f"  {label:<32s}: {len(recs):>6d} records")
        all_records.extend(recs)
    print(f"  {'TOTAL':<32s}: {len(all_records):>6d} records")

    if not all_records:
        print("\nERROR: No source records found. Check dataset paths.")
        return

    # ── Step 2: Truncate ─────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Step 2: Truncating source texts to 1024 tokens")
    print("=" * 60)
    for rec in all_records:
        rec["source_text"] = truncate_to_tokens(rec["source_text"], MAX_CONTEXT_TOKENS)

    # Dry-run: keep exactly 1 record
    if args.dry_run:
        all_records = all_records[:1]
        print(f"  [DRY RUN] Reduced to {len(all_records)} record(s)")

    # ── Step 3: Similarity model ─────────────────────────────────────
    print("\n" + "=" * 60)
    print("Step 3: Loading similarity model (faithfulness filter)")
    print("=" * 60)
    print("  Loading: paraphrase-multilingual-MiniLM-L12-v2")
    sim_model = SentenceTransformer(
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )

    # ── Step 4: Generation ───────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Step 4: Qwen3-32B Oracle Teacher → master records")
    print("=" * 60)
    master_records = await generate_master(
        all_records,
        sim_model,
        concurrency=concurrency,
        max_per_style=max_per_style,
    )
    total_in  = len(all_records)
    total_out = len(master_records)
    print(f"\n  Passed similarity filter: {total_out} / {total_in} records "
          f"({100*total_out/max(total_in,1):.1f}%)")

    if not master_records:
        print("  WARNING: 0 records passed. Check API output and similarity threshold.")
        return

    # ── Step 5: Save master JSONL ────────────────────────────────────
    print("\n" + "=" * 60)
    print("Step 5: Saving master_dataset.jsonl")
    print("=" * 60)
    random.seed(42)
    random.shuffle(master_records)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for rec in master_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"  Saved: {OUTPUT_FILE}  ({total_out} records)")

    # ── Step 6: Statistics ───────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Step 6: Dataset statistics")
    print("=" * 60)
    print(f"  {'Style':<20s}  {'Count':>6s}  {'Avg Sim':>8s}")
    print("  " + "-" * 40)
    for sk in STYLES:
        subset = [r for r in master_records if r["style_key"] == sk]
        if not subset:
            continue
        avg_sim = sum(r["similarity"] for r in subset) / len(subset)
        print(f"  {sk:<20s}  {len(subset):>6d}  {avg_sim:>8.4f}")

    # ── Step 7: Validate ─────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Step 7: Schema validation")
    print("=" * 60)
    validate_master(OUTPUT_FILE)

    # ── Step 8: Show dry-run sample ──────────────────────────────────
    if args.dry_run and master_records:
        print("\n" + "=" * 60)
        print("Step 8: [DRY RUN] Sample output")
        print("=" * 60)
        sample = master_records[0]
        for field in REQUIRED_FIELDS:
            val = str(sample.get(field, ""))
            preview = val[:120].replace("\n", " ") + ("..." if len(val) > 120 else "")
            print(f"  {field:<22s}: {preview}")

    print("\nDone.")


if __name__ == "__main__":
    asyncio.run(main())
