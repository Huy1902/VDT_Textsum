
import os
import json
import argparse
import random
import re
import asyncio
from tqdm import tqdm
from collections import Counter, defaultdict
from dotenv import load_dotenv
from openai import AsyncOpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

from inference_pipeline import naturalize_summary  # noqa: F401 – kept for compatibility

load_dotenv()

BASE_URL   = os.getenv("API_BASE_URL", "https://mkp-api.fptcloud.jp")
API_KEY    = os.getenv("FPT_KEY")
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen3.6-27B")

client = AsyncOpenAI(api_key=API_KEY, base_url=BASE_URL)

# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

PAIRWISE_PROMPT = """\
Bạn là một chuyên gia đánh giá tóm tắt văn bản tiếng Việt.
Nhiệm vụ của bạn là so sánh hai bản tóm tắt (Tóm tắt A và Tóm tắt B) dựa trên Văn bản gốc được cung cấp.

Bạn CHỈ ĐƯỢC đánh giá dựa trên 3 tiêu chí sau:
1. Tính trung thực (Faithfulness): Tóm tắt có bịa đặt thông tin (hallucinate), sai lệch thực tế hoặc mâu thuẫn với Văn bản gốc không?
2. Độ bao quát (Coverage): Tóm tắt có bao hàm được các thông tin quan trọng nhất, cốt lõi nhất từ Văn bản gốc không?
3. Cấu trúc và Văn phong (Structure & Style): Tóm tắt có tuân thủ cấu trúc được yêu cầu và văn phong phù hợp không? Việc tuân thủ đúng định dạng cấu trúc là một điểm cộng (plus point).

QUY TẮC QUAN TRỌNG:
- BỎ QUA các lỗi chính tả nhỏ. Tập trung vào chất lượng thông tin, sự trung thực và cấu trúc của bản tóm tắt.

Văn bản gốc:
{source_text}

Tóm tắt A:
{summary_a}

Tóm tắt B:
{summary_b}

Hãy đưa ra lập luận từng bước (step-by-step reasoning) bằng tiếng Việt để so sánh hai bản tóm tắt về Tính trung thực, Độ bao quát, và Cấu trúc.
Cuối cùng, ở DÒNG CUỐI CÙNG của câu trả lời, bạn BẮT BUỘC phải đưa ra phán quyết chung cuộc theo đúng định dạng sau:
Winner: A
(hoặc Winner: B, hoặc Winner: Tie)
"""

# G-Eval prompt — scores one summary absolutely (Liu et al., 2023).
# Four dimensions: the standard three + Structure & Style, which directly
# captures what the GRPO reward function was trained to optimize.
# Output uses JSON to avoid triggering the API's loop-detection heuristic.
GEVAL_PROMPT = """\
Bạn là chuyên gia đánh giá tóm tắt văn bản tiếng Việt.
Hãy chấm điểm (1–5) cho bản tóm tắt bên dưới trên BỐN tiêu chí.

Văn bản gốc:
{source_text}

Bản tóm tắt cần đánh giá:
{summary}

Bốn tiêu chí (thang điểm 1–5):
- Tính nhất quán (Consistency): tóm tắt có bịa đặt hoặc mâu thuẫn với văn bản gốc không?
  (1 = nhiều lỗi sai, 5 = hoàn toàn trung thực)
- Độ liên quan (Relevance): tóm tắt có bao hàm thông tin quan trọng nhất không?
  (1 = bỏ sót nhiều, 5 = đầy đủ)
- Mạch lạc (Coherence): văn phong có mạch lạc, rõ ràng không?
  (1 = rối rắm, 5 = rất mạch lạc)
  (1 = hoàn toàn không tuân thủ cấu trúc, 5 = tuân thủ hoàn hảo cả cấu trúc và văn phong)

Sau khi lập luận ngắn gọn về từng tiêu chí, hãy kết thúc bằng đúng một đối tượng JSON (không thêm gì khác sau đó):
{{"consistency": <1-5>, "relevance": <1-5>, "coherence": <1-5>}}
"""

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="LLM-as-Judge: Pairwise Win-Rate + G-Eval absolute scoring"
    )
    p.add_argument("--file-a",       type=str, required=True, help="JSONL output from Model A (e.g. SFT)")
    p.add_argument("--file-b",       type=str, required=True, help="JSONL output from Model B (e.g. GRPO)")
    p.add_argument("--name-a",       type=str, default="Model A", help="Display name for Model A")
    p.add_argument("--name-b",       type=str, default="Model B", help="Display name for Model B")
    p.add_argument("--concurrency",  type=int, default=10, help="Number of concurrent API calls")
    p.add_argument("--output-file",  type=str, default="judge_results.jsonl",
                   help="Where to save detailed results (pairwise + G-Eval per sample)")
    p.add_argument("--geval-only",   action="store_true",
                   help="Skip pairwise comparison; run G-Eval scoring only")
    p.add_argument("--pairwise-only", action="store_true",
                   help="Skip G-Eval scoring; run pairwise comparison only (original behaviour)")
    return p.parse_args()

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_data(file_a: str, file_b: str) -> list[dict]:
    with open(file_a, 'r', encoding='utf-8') as fa:
        data_a = [json.loads(line) for line in fa if line.strip()]
    with open(file_b, 'r', encoding='utf-8') as fb:
        data_b = [json.loads(line) for line in fb if line.strip()]

    dict_b = {item['source_text']: item for item in data_b}

    paired = []
    for item_a in data_a:
        src = item_a['source_text']
        if src in dict_b:
            paired.append({
                'source_text': src,
                'summary_a':   item_a['summary'],
                'summary_b':   dict_b[src]['summary'],
            })
    return paired

# ---------------------------------------------------------------------------
# Shared API helpers
# ---------------------------------------------------------------------------

def strip_thinking(text: str) -> str:
    """Remove Qwen3 <think>...</think> chain-of-thought blocks."""
    return re.sub(r"<think>.*?(?:</think>|$)", "", text, flags=re.DOTALL).strip()

@retry(stop=stop_after_attempt(5), wait=wait_exponential(multiplier=1, min=2, max=30))
async def call_api(prompt: str) -> str:
    response = await client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": "Bạn là một trợ lý AI khách quan, công bằng và tỉ mỉ."},
            {"role": "user",   "content": prompt},
        ],
        temperature=0.1,
        max_tokens=4096,
    )
    raw = response.choices[0].message.content or ""
    return strip_thinking(raw)

# ---------------------------------------------------------------------------
# Pairwise helpers
# ---------------------------------------------------------------------------

def extract_winner(response: str) -> str:
    lines = [line.strip() for line in response.strip().split('\n') if line.strip()]
    if not lines:
        return "Unknown"

    last_line = lines[-1].upper()
    if "WINNER: A" in last_line:
        return "A"
    elif "WINNER: B" in last_line:
        return "B"
    elif "WINNER: TIE" in last_line:
        return "Tie"

    m = re.search(r"WINNER:\s*(A|B|TIE)", response.upper())
    if m:
        return m.group(1).title() if m.group(1).upper() == "TIE" else m.group(1).upper()

    return "Unknown"

async def process_pairwise(item: dict, sem: asyncio.Semaphore) -> dict:
    async with sem:
        swap = random.choice([True, False])

        if swap:
            prompt = PAIRWISE_PROMPT.format(
                source_text=item['source_text'],
                summary_a=item['summary_b'],
                summary_b=item['summary_a'],
            )
        else:
            prompt = PAIRWISE_PROMPT.format(
                source_text=item['source_text'],
                summary_a=item['summary_a'],
                summary_b=item['summary_b'],
            )

        try:
            response     = await call_api(prompt)
            winner_raw   = extract_winner(response)

            if winner_raw == "A":
                actual_winner = "B" if swap else "A"
            elif winner_raw == "B":
                actual_winner = "A" if swap else "B"
            else:
                actual_winner = winner_raw  # Tie or Unknown
        except Exception as e:
            print(f"  [ERROR] Pairwise API call failed: {e}")
            response, actual_winner = str(e), "Unknown"

        return {
            "pairwise_reasoning": response,
            "swapped_in_prompt":  swap,
            "winner":             actual_winner,
        }

# ---------------------------------------------------------------------------
# G-Eval helpers
# ---------------------------------------------------------------------------

GEVAL_DIMENSIONS = ["Consistency", "Relevance", "Coherence"]

def parse_geval_scores(response: str) -> dict[str, float | None]:
    """Extract scores from the G-Eval JSON response.

    Tries to parse the trailing JSON block first; falls back to regex so
    the evaluation degrades gracefully if the model adds extra commentary.
    """
    # Primary: parse the trailing JSON block (4-key schema).
    # Also accepts the legacy 3-key schema so old result files remain readable.
    m = re.search(
        r'\{[^}]*"consistency"\s*:\s*([1-5])[^}]*"relevance"\s*:\s*([1-5])[^}]*'
        r'"coherence"\s*:\s*([1-5])[^}]*\}',
        response,
        re.IGNORECASE | re.DOTALL,
    )
    if m:
        # Try to extract structure_style from the same block
        ss = re.search(r'"structure_style"\s*:\s*([1-5])', m.group(0), re.IGNORECASE)
        return {
            "Consistency":     float(m.group(1)),
            "Relevance":       float(m.group(2)),
            "Coherence":       float(m.group(3)),
            "Structure_Style": float(ss.group(1)) if ss else None,
        }

    # Fallback: key: value lines (handles cases where JSON wrapping is omitted)
    scores: dict[str, float | None] = {}
    for dim in GEVAL_DIMENSIONS:
        # Map internal key name to the Vietnamese/English label the model might emit
        search_key = "structure" if dim == "Structure_Style" else dim
        fm = re.search(rf"{search_key}\s*[:\-]\s*([1-5])", response, re.IGNORECASE)
        scores[dim] = float(fm.group(1)) if fm else None
    return scores

async def score_one(source: str, summary: str, sem: asyncio.Semaphore) -> dict[str, float | None]:
    """Call G-Eval for a single (source, summary) pair."""
    async with sem:
        try:
            prompt   = GEVAL_PROMPT.format(source_text=source, summary=summary)
            response = await call_api(prompt)
            return parse_geval_scores(response)
        except Exception as e:
            err = str(e)
            if "looping content" in err.lower():
                # The API flagged the output; record as missing rather than retrying
                print("  [WARN] G-Eval skipped (loop-detection flag) — recording as None")
            else:
                print(f"  [ERROR] G-Eval API call failed: {e}")
            return {dim: None for dim in GEVAL_DIMENSIONS}  # 4 dims

async def process_geval(item: dict, sem: asyncio.Semaphore) -> dict:
    """Score both summaries independently via G-Eval."""
    scores_a, scores_b = await asyncio.gather(
        score_one(item['source_text'], item['summary_a'], sem),
        score_one(item['source_text'], item['summary_b'], sem),
    )
    return {"geval_a": scores_a, "geval_b": scores_b}

# ---------------------------------------------------------------------------
# Reporting helpers
# ---------------------------------------------------------------------------

def print_pairwise_report(stats: Counter, name_a: str, name_b: str) -> None:
    total = stats['A'] + stats['B'] + stats['Tie']
    print("\n" + "=" * 55)
    print("PAIRWISE WIN-RATE")
    print("=" * 55)
    print(f"  {name_a:30s} wins : {stats['A']}")
    print(f"  {name_b:30s} wins : {stats['B']}")
    print(f"  {'Ties':30s}      : {stats['Tie']}")
    print(f"  {'Unknown / Errors':30s}  : {stats['Unknown']}")
    if total > 0:
        wr_a = (stats['A'] + 0.5 * stats['Tie']) / total * 100
        wr_b = (stats['B'] + 0.5 * stats['Tie']) / total * 100
        print("\n  Adjusted Win-Rate (Tie = 0.5 win):")
        print(f"    {name_a}: {wr_a:.2f}%")
        print(f"    {name_b}: {wr_b:.2f}%")

def print_geval_report(
    accum_a: dict[str, list],
    accum_b: dict[str, list],
    name_a: str,
    name_b: str,
) -> None:
    print("\n" + "=" * 60)
    print("G-EVAL SCORES  (Liu et al., 2023)  — scale 1–5")
    print("  (* Structure & Style = primary GRPO reward objective)")
    print("=" * 60)
    header = f"  {'Dimension':20s} | {name_a:>12s} | {name_b:>12s}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    dim_labels = {
        "Consistency":     "Consistency",
        "Relevance":       "Relevance",
        "Coherence":       "Coherence",
        "Structure_Style": "Structure & Style *",
    }
    for dim in GEVAL_DIMENSIONS:
        vals_a = [v for v in accum_a[dim] if v is not None]
        vals_b = [v for v in accum_b[dim] if v is not None]
        mean_a = sum(vals_a) / len(vals_a) if vals_a else float('nan')
        mean_b = sum(vals_b) / len(vals_b) if vals_b else float('nan')
        label  = dim_labels.get(dim, dim)
        print(f"  {label:20s} | {mean_a:>12.3f} | {mean_b:>12.3f}")

    # Overall G-Eval (mean of all three dimensions)
    all_a = [v for dim in GEVAL_DIMENSIONS for v in accum_a[dim] if v is not None]
    all_b = [v for dim in GEVAL_DIMENSIONS for v in accum_b[dim] if v is not None]
    overall_a = sum(all_a) / len(all_a) if all_a else float('nan')
    overall_b = sum(all_b) / len(all_b) if all_b else float('nan')
    print("  " + "-" * (len(header) - 2))
    print(f"  {'Overall':15s} | {overall_a:>12.3f} | {overall_b:>12.3f}")

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

async def main_async():
    args = parse_args()

    if not API_KEY:
        print("ERROR: FPT_KEY not found in .env or environment.")
        return

    if args.geval_only and args.pairwise_only:
        print("ERROR: --geval-only and --pairwise-only are mutually exclusive.")
        return

    run_pairwise = not args.geval_only
    run_geval    = not args.pairwise_only

    print(f"Loading data:\n  A: {args.file_a}\n  B: {args.file_b}")
    paired_data = load_data(args.file_a, args.file_b)
    print(f"Found {len(paired_data)} overlapping examples.")
    if not paired_data:
        print("No overlapping examples. Exiting.")
        return

    print(f"\nJudge model : {MODEL_NAME} @ {BASE_URL}")
    print(f"Metrics     : {'Pairwise Win-Rate + G-Eval' if (run_pairwise and run_geval) else ('Pairwise Win-Rate' if run_pairwise else 'G-Eval only')}")

    sem     = asyncio.Semaphore(args.concurrency)
    stats   = Counter()
    accum_a: dict[str, list] = defaultdict(list)  # G-Eval dim → scores for model A
    accum_b: dict[str, list] = defaultdict(list)

    print("\nStarting evaluation …")

    with open(args.output_file, 'w', encoding='utf-8') as out_f:

        # Build one task per sample that runs both sub-tasks concurrently
        async def evaluate_sample(item: dict) -> dict:
            result = {
                "source_text": item['source_text'],
                "summary_a":   item['summary_a'],
                "summary_b":   item['summary_b'],
            }
            tasks = {}
            if run_pairwise:
                tasks['pairwise'] = process_pairwise(item, sem)
            if run_geval:
                tasks['geval'] = process_geval(item, sem)

            gathered = await asyncio.gather(*tasks.values())
            for key, res in zip(tasks.keys(), gathered):
                result.update(res)
            return result

        coros = [evaluate_sample(item) for item in paired_data]

        for coro in tqdm(asyncio.as_completed(coros), total=len(coros)):
            r = await coro

            # Accumulate pairwise
            if run_pairwise:
                stats[r.get('winner', 'Unknown')] += 1

            # Accumulate G-Eval
            if run_geval:
                for dim in GEVAL_DIMENSIONS:
                    accum_a[dim].append(r['geval_a'].get(dim))
                    accum_b[dim].append(r['geval_b'].get(dim))

            out_f.write(json.dumps(r, ensure_ascii=False) + '\n')
            out_f.flush()

    # ---- Final report ----
    if run_pairwise:
        print_pairwise_report(stats, args.name_a, args.name_b)

    if run_geval:
        print_geval_report(accum_a, accum_b, args.name_a, args.name_b)

    print(f"\nDetailed results saved to: {args.output_file}")


def main():
    asyncio.run(main_async())


if __name__ == "__main__":
    main()
