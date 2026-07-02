"""
llm_judge.py
────────────
Pairwise LLM judge to compare two abstractor models (e.g., SFT vs GRPO).
Specifically evaluates Faithfulness (no hallucinations) and Coverage (captures key points),
independent of structural tags or style.

Uses the FPT API (Qwen3-32B) for evaluation, matching the logic in generate_master_dataset.py.
Outputs are automatically stripped of structural tags (naturalized) before judging.

Usage:
  1. Generate outputs for both models using inference_pipeline.py:
     python inference_pipeline.py --input-file sample.jsonl --abstractor-path sft_adapter --output-file out_sft.jsonl
     python inference_pipeline.py --input-file sample.jsonl --abstractor-path grpo_final --output-file out_grpo.jsonl

  2. Run the pairwise API judge:
     python llm_judge.py --file-a out_sft.jsonl --file-b out_grpo.jsonl \
                         --name-a "SFT" --name-b "GRPO"
"""

import os
import json
import argparse
import random
import re
import asyncio
from tqdm import tqdm
from collections import Counter
from dotenv import load_dotenv
from openai import AsyncOpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

# Import naturalize from your pipeline to clean up bracketed tags for the judge
from inference_pipeline import naturalize_summary

load_dotenv()

BASE_URL   = os.getenv("API_BASE_URL", "https://mkp-api.fptcloud.jp")
API_KEY    = os.getenv("FPT_KEY")
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen3-32B")

client = AsyncOpenAI(api_key=API_KEY, base_url=BASE_URL)

JUDGE_PROMPT = """Bạn là một chuyên gia đánh giá tóm tắt văn bản tiếng Việt.
Nhiệm vụ của bạn là so sánh hai bản tóm tắt (Tóm tắt A và Tóm tắt B) dựa trên Văn bản gốc được cung cấp.

Bạn CHỈ ĐƯỢC đánh giá dựa trên 3 tiêu chí sau:
1. Tính trung thực (Faithfulness): Tóm tắt có bịa đặt thông tin (hallucinate), sai lệch thực tế hoặc mâu thuẫn với Văn bản gốc không?
2. Độ bao quát (Coverage): Tóm tắt có bao hàm được các thông tin quan trọng nhất, cốt lõi nhất từ Văn bản gốc không?
3. Cấu trúc và Văn phong (Structure & Style): Tóm tắt có tuân thủ cấu trúc được yêu cầu và văn phong phù hợp không? Việc tuân thủ đúng định dạng cấu trúc là một điểm cộng(plus point).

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

def parse_args():
    p = argparse.ArgumentParser(description="Pairwise LLM-judge for Faithfulness & Coverage using API")
    p.add_argument("--file-a", type=str, required=True, help="JSONL output from Model A (e.g. SFT)")
    p.add_argument("--file-b", type=str, required=True, help="JSONL output from Model B (e.g. GRPO)")
    p.add_argument("--name-a", type=str, default="Model A", help="Name for Model A (for reporting)")
    p.add_argument("--name-b", type=str, default="Model B", help="Name for Model B (for reporting)")
    p.add_argument("--concurrency", type=int, default=10, help="Number of concurrent API calls")
    p.add_argument("--output-file", type=str, default="judge_results.jsonl", help="Where to save judge reasoning")
    return p.parse_args()

def load_data(file_a, file_b):
    with open(file_a, 'r', encoding='utf-8') as fa:
        data_a = [json.loads(line) for line in fa if line.strip()]
    with open(file_b, 'r', encoding='utf-8') as fb:
        data_b = [json.loads(line) for line in fb if line.strip()]

    # Index by source_text to ensure we compare the same examples
    dict_b = {item['source_text']: item for item in data_b}
    
    paired = []
    for item_a in data_a:
        src = item_a['source_text']
        if src in dict_b:
            paired.append({
                'source_text': src,
                'summary_a': item_a['summary'],
                'summary_b': dict_b[src]['summary']
            })
    return paired

def strip_thinking(text: str) -> str:
    """Remove Qwen3 <think>...</think> chain-of-thought blocks."""
    return re.sub(r"<think>.*?(?:</think>|$)", "", text, flags=re.DOTALL).strip()

@retry(stop=stop_after_attempt(5), wait=wait_exponential(multiplier=1, min=2, max=30))
async def call_judge_api(prompt: str) -> str:
    """Call the API judge with the given prompt."""
    response = await client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": "Bạn là một trợ lý AI khách quan, công bằng và tỉ mỉ."},
            {"role": "user",   "content": prompt},
        ],
        temperature=0.1,  # Low temp for evaluation
        max_tokens=4096,
    )
    raw = response.choices[0].message.content or ""
    return strip_thinking(raw)

def extract_winner(response: str) -> str:
    # Look for "Winner: X" at the end of the text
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
    
    # Fallback regex search
    m = re.search(r"WINNER:\s*(A|B|TIE)", response.upper())
    if m:
        return m.group(1).title() if m.group(1).upper() == "TIE" else m.group(1).upper()
        
    return "Unknown"

async def process_pair(item, sem: asyncio.Semaphore) -> dict:
    async with sem:
        # Do not strip structural tags so the judge can evaluate structure
        sum_a_clean = item['summary_a']
        sum_b_clean = item['summary_b']
        
        # Randomize order to avoid positional bias
        swap = random.choice([True, False])
        
        if swap:
            prompt = JUDGE_PROMPT.format(source_text=item['source_text'], summary_a=sum_b_clean, summary_b=sum_a_clean)
        else:
            prompt = JUDGE_PROMPT.format(source_text=item['source_text'], summary_a=sum_a_clean, summary_b=sum_b_clean)
            
        try:
            response = await call_judge_api(prompt)
            winner_raw = extract_winner(response)
            
            # Map back to A or B if swapped
            if winner_raw == "A":
                actual_winner = "B" if swap else "A"
            elif winner_raw == "B":
                actual_winner = "A" if swap else "B"
            else:
                actual_winner = winner_raw # Tie or Unknown
        except Exception as e:
            print(f"  [ERROR] API call failed: {e}")
            response = str(e)
            actual_winner = "Unknown"
            
        return {
            "source_text": item['source_text'],
            "summary_a": item['summary_a'],
            "summary_b": item['summary_b'],
            "swapped_in_prompt": swap,
            "judge_reasoning": response,
            "winner": actual_winner
        }

async def main_async():
    args = parse_args()
    
    if not API_KEY:
        print("ERROR: No FPT_KEY found in .env or environment variables.")
        return

    print(f"Loading data from:\n  A: {args.file_a}\n  B: {args.file_b}")
    paired_data = load_data(args.file_a, args.file_b)
    print(f"Found {len(paired_data)} overlapping examples.")
    if not paired_data:
        print("No overlapping examples found. Exiting.")
        return

    print(f"\nUsing API judge model: {MODEL_NAME} at {BASE_URL}")
    print("Summaries will be evaluated WITH structural tags to assess formatting and style.")

    stats = Counter()
    sem = asyncio.Semaphore(args.concurrency)
    results = []

    print("\nStarting evaluation via API...")
    
    with open(args.output_file, 'w', encoding='utf-8') as out_f:
        # We can run them in batches or all together using gather
        # Using a progress bar with asyncio.as_completed is nice, but gather with tqdm is easier
        tasks = [process_pair(item, sem) for item in paired_data]
        
        for coro in tqdm(asyncio.as_completed(tasks), total=len(tasks)):
            result_obj = await coro
            
            stats[result_obj['winner']] += 1
            results.append(result_obj)
            
            out_f.write(json.dumps(result_obj, ensure_ascii=False) + '\n')
            out_f.flush()

    print("\n" + "="*50)
    print("EVALUATION RESULTS")
    print("="*50)
    print(f"{args.name_a} (Model A) Wins : {stats['A']}")
    print(f"{args.name_b} (Model B) Wins : {stats['B']}")
    print(f"Ties                 : {stats['Tie']}")
    print(f"Unknown / Errors     : {stats['Unknown']}")
    
    total = stats['A'] + stats['B'] + stats['Tie']
    if total > 0:
        win_rate_a = (stats['A'] + 0.5 * stats['Tie']) / total * 100
        win_rate_b = (stats['B'] + 0.5 * stats['Tie']) / total * 100
        print("\nAdjusted Win Rate (counting Tie as 0.5 win):")
        print(f"  {args.name_a}: {win_rate_a:.2f}%")
        print(f"  {args.name_b}: {win_rate_b:.2f}%")
        
    print(f"\nSaved detailed reasoning to {args.output_file}")

def main():
    asyncio.run(main_async())

if __name__ == "__main__":
    main()
