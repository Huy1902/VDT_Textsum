import json
import logging
import argparse
import random
from typing import Dict, List, Any, Tuple
from collections import defaultdict
import pandas as pd
from datasets import Dataset
import torch
from tqdm import tqdm
import asyncio
import jsonlines
from sentence_transformers import SentenceTransformer, util
from transformers import AutoModelForCausalLM, AutoTokenizer

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

VALID_STYLES = ["báo chí", "sinh hoạt", "chính luận", "khoa học", "hành chính"]

STYLE_DEFINITIONS = """Báo chí:
* khách quan
* ngắn gọn
* đưa tin
* tiêu đề hóa

Sinh hoạt:
* gần gũi
* dễ hiểu
* giao tiếp đời thường

Chính luận:
* lập luận
* phân tích
* nhấn mạnh quan điểm

Khoa học:
* chính xác
* khách quan
* thuật ngữ rõ ràng

Hành chính:
* trang trọng
* quy chuẩn
* mang tính báo cáo"""

def parse_sft_dataset(file_paths: List[str]) -> List[Dict[str, Any]]:
    logging.info(f"Step 1: Parsing SFT dataset from {file_paths}")
    records = []
    
    for file_path in file_paths:
        with jsonlines.open(file_path) as reader:
            for obj in reader:
                article = None
                summary = None
                
                for msg in obj.get("messages", []):
                    if msg.get("role") == "user":
                        article = msg.get("content")
                    elif msg.get("role") == "assistant":
                        summary = msg.get("content")
                        
                style = obj.get("style", "").strip().lower()
                
                if not article or not summary or not style:
                    continue
                    
                if style not in VALID_STYLES:
                    logging.warning(f"Invalid style found: {style}")
                    continue
                    
                records.append({
                    "article": article,
                    "style": style,
                    "summary": summary,
                    "domain": obj.get("domain", "unknown")
                })
                
    # Generate statistics
    total_samples = len(records)
    style_counts = {s: 0 for s in VALID_STYLES}
    article_lengths = []
    summary_lengths = []
    
    for r in records:
        style_counts[r["style"]] += 1
        article_lengths.append(len(r["article"].split()))
        summary_lengths.append(len(r["summary"].split()))
        
    avg_article_len = sum(article_lengths) / total_samples if total_samples > 0 else 0
    avg_summary_len = sum(summary_lengths) / total_samples if total_samples > 0 else 0
    
    logging.info("--- Step 1 Statistics ---")
    logging.info(f"Total samples: {total_samples}")
    logging.info(f"Style distribution: {style_counts}")
    logging.info(f"Average article length (words): {avg_article_len:.2f}")
    logging.info(f"Average summary length (words): {avg_summary_len:.2f}")
    
    return records

def group_records_by_article(records: List[Dict[str, Any]]) -> Dict[str, Dict[str, str]]:
    logging.info("Step 2: Grouping records by article")
    grouped = defaultdict(dict)
    for r in records:
        grouped[r["article"]][r["style"]] = r["summary"]
    return grouped

def detect_incomplete_articles(grouped_records: Dict[str, Dict[str, str]]) -> Tuple[Dict[str, Dict[str, str]], Dict[str, Dict[str, str]]]:
    logging.info("Step 3: Detecting incomplete articles")
    complete = {}
    incomplete = {}
    
    for article, summaries in grouped_records.items():
        if len(summaries) == len(VALID_STYLES):
            complete[article] = summaries
        else:
            incomplete[article] = summaries
            
    logging.info(f"Complete articles: {len(complete)}")
    logging.info(f"Incomplete articles: {len(incomplete)}")
    return complete, incomplete

async def generate_missing_styles_async(incomplete_articles: Dict[str, Dict[str, str]], generator_model_name: str, max_concurrent: int = 10) -> Tuple[Dict[str, Dict[str, str]], int]:
    import os
    from dotenv import load_dotenv
    from openai import AsyncOpenAI
    import re
    
    load_dotenv()
    BASE_URL = os.getenv("API_BASE_URL", "https://mkp-api.fptcloud.com")
    API_KEY = os.getenv("FPT_KEY")
    # Determine the model name from env if not provided, else fallback to Qwen3-32B
    MODEL_NAME = os.getenv("MODEL_NAME", "Qwen3.6-27B")
    
    logging.info(f"Step 4: Generating missing styles using {MODEL_NAME} via FPT API (Async, max_concurrent={max_concurrent})")
    
    if len(incomplete_articles) == 0:
        logging.info("No incomplete articles found.")
        return incomplete_articles, 0

    client = AsyncOpenAI(api_key=API_KEY, base_url=BASE_URL)
    
    def strip_thinking(text: str) -> str:
        """Strip <think>...</think> blocks from Qwen3 model outputs."""
        return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

    semaphore = asyncio.Semaphore(max_concurrent)
    generated_count = 0
    
    async def fetch_style(article, summaries, existing_styles, target_style):
        chosen_style = existing_styles[0]
        chosen_summary = summaries[chosen_style]
        prompt = f"""You are an expert Vietnamese editor.

Your task is to rewrite a summary into another style.

Requirements:
1. Preserve factual information.
2. Preserve key content.
3. Preserve compression ratio.
4. Change only writing style.
5. Strongly reflect target style.
6. No hallucination.
7. Natural Vietnamese.

Style definitions:
{STYLE_DEFINITIONS}

Input:
- Article: {article}
- Existing chosen summary: {chosen_summary}
- Chosen style: {chosen_style}
- Target style: {target_style}

Return only the rewritten summary."""
        
        async with semaphore:
            try:
                response = await client.chat.completions.create(
                    model=MODEL_NAME,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.7,
                    max_tokens=1024,
                )
                generated_text = response.choices[0].message.content
                if generated_text:
                    return article, target_style, strip_thinking(generated_text)
            except Exception as e:
                logging.error(f"Error generating style {target_style}: {e}")
        return article, target_style, None

    tasks = []
    for article, summaries in incomplete_articles.items():
        existing_styles = list(summaries.keys())
        missing_styles = [s for s in VALID_STYLES if s not in existing_styles]
        for target_style in missing_styles:
            tasks.append(fetch_style(article, summaries, existing_styles, target_style))
            
    for coro in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="Generating styles"):
        article, target_style, generated_text = await coro
        if generated_text:
            incomplete_articles[article][target_style] = generated_text
            generated_count += 1
            
    return incomplete_articles, generated_count

def create_dpo_pairs(articles_dict: Dict[str, Dict[str, str]]) -> List[Dict[str, Any]]:
    logging.info("Step 5: Creating DPO pairs")
    dpo_pairs = []
    
    for article, summaries in articles_dict.items():
        # Ensure all styles are present to make pairs
        available_styles = list(summaries.keys())
        
        for s in available_styles:
            chosen = summaries[s]
            
            for t in available_styles:
                if t != s:
                    rejected = summaries[t]
                    
                    prompt = f"Tóm tắt văn bản theo phong cách {s}.\n\nVăn bản:\n{article}"
                    
                    dpo_pairs.append({
                        "prompt": prompt,
                        "chosen": chosen,
                        "rejected": rejected,
                        "chosen_style": s,
                        "rejected_style": t
                    })
                    
    logging.info(f"Created {len(dpo_pairs)} DPO pairs")
    return dpo_pairs

def mine_hard_negatives(dpo_pairs: List[Dict[str, Any]], batch_size: int = 32) -> List[Dict[str, Any]]:
    logging.info("Step 6: Hard Negative Mining")
    model_name = "paraphrase-multilingual-mpnet-base-v2"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    similarity_model = SentenceTransformer(model_name, device=device)
    
    # Process in batches for efficiency
    for i in tqdm(range(0, len(dpo_pairs), batch_size), desc="Computing similarity"):
        batch = dpo_pairs[i:i+batch_size]
        chosen_texts = [p["chosen"] for p in batch]
        rejected_texts = [p["rejected"] for p in batch]
        
        # Compute embeddings
        chosen_embs = similarity_model.encode(chosen_texts, convert_to_tensor=True, show_progress_bar=False)
        rejected_embs = similarity_model.encode(rejected_texts, convert_to_tensor=True, show_progress_bar=False)
        
        # Compute cosine similarities
        cosine_scores = util.cos_sim(chosen_embs, rejected_embs).diagonal().cpu().tolist()
        
        for j, score in enumerate(cosine_scores):
            batch[j]["similarity_score"] = float(score)
            batch[j]["hard_negative"] = bool(score > 0.8)
            
    return dpo_pairs

def create_final_datasets(dpo_pairs: List[Dict[str, Any]], output_dir: str, seed: int = 42) -> Tuple[int, int]:
    import os
    logging.info(f"Step 7: Creating final datasets in {output_dir}")
    os.makedirs(output_dir, exist_ok=True)
    
    # Shuffle with deterministic seed
    random.seed(seed)
    random.shuffle(dpo_pairs)
    
    split_idx = int(len(dpo_pairs) * 0.9)
    train_pairs = dpo_pairs[:split_idx]
    val_pairs = dpo_pairs[split_idx:]
    
    train_path = os.path.join(output_dir, "train_dpo.jsonl")
    val_path = os.path.join(output_dir, "val_dpo.jsonl")
    
    with jsonlines.open(train_path, mode='w') as writer:
        writer.write_all(train_pairs)
        
    with jsonlines.open(val_path, mode='w') as writer:
        writer.write_all(val_pairs)
        
    return len(train_pairs), len(val_pairs)

def generate_statistics_report(
    total_articles: int,
    complete_count: int,
    incomplete_count: int,
    generated_summaries: int,
    dpo_pairs: List[Dict[str, Any]],
    train_size: int,
    val_size: int
):
    logging.info("Step 8: Generating statistics report")
    
    total_dpo_pairs = len(dpo_pairs)
    pairs_per_style = defaultdict(int)
    hard_negatives = 0
    
    for p in dpo_pairs:
        pairs_per_style[p["chosen_style"]] += 1
        if p["hard_negative"]:
            hard_negatives += 1
            
    hard_negative_ratio = hard_negatives / total_dpo_pairs if total_dpo_pairs > 0 else 0
    
    report = f"""
    === DPO Dataset Generation Report ===
    Total articles: {total_articles}
    Complete articles: {complete_count}
    Incomplete articles: {incomplete_count}
    Generated summaries: {generated_summaries}
    
    Total DPO pairs: {total_dpo_pairs}
    Pairs per style:
"""
    for style, count in pairs_per_style.items():
        report += f"      - {style}: {count}\n"
        
    report += f"""
    Hard negative ratio: {hard_negative_ratio:.2%} ({hard_negatives}/{total_dpo_pairs})
    Train size: {train_size}
    Validation size: {val_size}
    =====================================
"""
    print(report)
    with open("dpo_statistics_report.txt", "w", encoding="utf-8") as f:
        f.write(report)

def main():
    parser = argparse.ArgumentParser(description="Convert SFT dataset to DPO dataset for Controllable Summarization")
    parser.add_argument("--sft_files", nargs="+", required=True, help="List of SFT JSONL files")
    parser.add_argument("--output_dir", type=str, default="dpo_data", help="Output directory")
    parser.add_argument("--generator_model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct", help="LLM for generating missing styles")
    parser.add_argument("--skip_generation", action="store_true", help="Skip generation for incomplete articles")
    parser.add_argument("--max_articles", type=int, default=None, help="Maximum number of articles to process (useful for testing and faster runs)")
    args = parser.parse_args()
    
    records = parse_sft_dataset(args.sft_files)
    grouped_records = group_records_by_article(records)
    
    if args.max_articles is not None:
        logging.info(f"Limiting dataset to {args.max_articles} articles (prioritizing least incomplete)")
        # Sort by number of existing styles (descending)
        sorted_items = sorted(grouped_records.items(), key=lambda x: len(x[1]), reverse=True)
        grouped_records = dict(sorted_items[:args.max_articles])
        
    total_articles = len(grouped_records)
    
    complete, incomplete = detect_incomplete_articles(grouped_records)
    
    if not args.skip_generation:
        incomplete, generated_count = asyncio.run(generate_missing_styles_async(incomplete, args.generator_model))
        for k, v in incomplete.items():
            if len(v) == len(VALID_STYLES):
                complete[k] = v
    else:
        logging.info("Skipping generation.")
        generated_count = 0
        
    # Merge complete and partially complete to utilize all available styles for DPO pairs
    all_articles_for_dpo = {**complete}
    for k, v in incomplete.items():
        if len(v) >= 2:
            all_articles_for_dpo[k] = v
            
    dpo_pairs = create_dpo_pairs(all_articles_for_dpo)
    
    if not dpo_pairs:
        logging.warning("No DPO pairs created. Exiting.")
        return
        
    dpo_pairs = mine_hard_negatives(dpo_pairs)
    train_size, val_size = create_final_datasets(dpo_pairs, args.output_dir)
    
    generate_statistics_report(
        total_articles=total_articles,
        complete_count=len(complete),
        incomplete_count=len(incomplete),
        generated_summaries=generated_count,
        dpo_pairs=dpo_pairs,
        train_size=train_size,
        val_size=val_size
    )

if __name__ == "__main__":
    main()
