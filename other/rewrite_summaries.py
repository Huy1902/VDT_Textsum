import os
import asyncio
import random
import pandas as pd
from dotenv import load_dotenv

load_dotenv()
from tqdm.asyncio import tqdm
from tenacity import retry, stop_after_attempt, wait_exponential
from openai import AsyncOpenAI

# Import the dataset loading functions from your previous script
from load_standardize_datasets import load_vietnews, load_wikilingua

# Configure OpenAI client pointing to FPT Cloud (or your preferred endpoint)
BASE_URL = os.getenv("API_BASE_URL", "https://mkp-api.fptcloud.com")
API_KEY = os.getenv("FPT_KEY")
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen3.6-27B") 

client = AsyncOpenAI(api_key=API_KEY, base_url=BASE_URL)

SYSTEM_PROMPT = """You are an expert Vietnamese linguistic editor. Rewrite the existing Vietnamese summary into the format requested. Rules: 1. Faithfulness: No new facts, no hallucinations. Do not remove core entities. 2. Tone: Maintain original tone (objective for news, action-oriented for how-to). 3. Format: If [ĐỊNH DẠNG: danh sách], output a bulleted/numbered list. If [ĐỊNH DẠNG: đoạn văn], output a single continuous paragraph. 4. Compression: Maintain original word count. 5. Output ONLY the rewritten text without filler."""

@retry(stop=stop_after_attempt(5), wait=wait_exponential(multiplier=1, min=2, max=30))
async def rewrite_summary(target_text: str, format_instruction: str) -> str:
    user_prompt = f"Original Summary:\n{target_text}\n\nRequested Format:\n{format_instruction}\n\nPlease rewrite the original summary to strictly match the requested format."
    
    response = await client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.3,
        max_tokens=4096,
    )
    
    content = response.choices[0].message.content
    if content is None:
        print(f"Warning: API returned None content. Response object: {response}")
        return ""
    return content.strip()

async def process_batch(df: pd.DataFrame, concurrency: int = 10) -> pd.DataFrame:
    sem = asyncio.Semaphore(concurrency)
    
    async def bounded_rewrite(idx, target_text, format_instruction):
        async with sem:
            try:
                rewritten = await rewrite_summary(target_text, format_instruction)
                return idx, rewritten
            except Exception as e:
                print(f"Error on index {idx}: {e}")
                return idx, ""
                
    tasks = []
    for idx, row in df.iterrows():
        tasks.append(bounded_rewrite(idx, row['target_text'], row['format_instruction']))
        
    results = []
    for f in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="Rewriting Summaries"):
        result = await f
        results.append(result)
        
    results.sort(key=lambda x: x[0])
    
    df_result = df.copy()
    df_result["rewritten_target_text"] = [r[1] for r in results]
    return df_result

def load_and_standardize(split_name: str) -> pd.DataFrame:
    """Loads and standardizes a specific split (train, val, or test)."""
    vietnews_dir = f"vietnews-master/data/{split_name}_tokenized"
    wikilingua_path = f"wikilingua/{split_name}.json"
    
    df_vietnews = load_vietnews(vietnews_dir)
    df_wikilingua = load_wikilingua(wikilingua_path)
    
    df_vietnews["source_text"] = "[TÓM TẮT TIN TỨC] " + df_vietnews["source_text"]
    df_wikilingua["source_text"] = "[TÓM TẮT HƯỚNG DẪN] " + df_wikilingua["source_text"]
    
    return pd.concat([df_vietnews, df_wikilingua], ignore_index=True)

async def build_train_split():
    print("Preparing train split...")
    df_train_combined = load_and_standardize("train")
    
    df_baseline = df_train_combined.sample(frac=0.8, random_state=42)
    df_augmentation = df_train_combined.drop(df_baseline.index).copy()
    
    format_choices = ["[ĐỊNH DẠNG: đoạn văn]", "[ĐỊNH DẠNG: danh sách]"]
    df_augmentation["format_instruction"] = random.choices(format_choices, k=len(df_augmentation))
    
    df_augmentation["source_text"] = df_augmentation.apply(
        lambda row: row["source_text"].replace("] ", f"] {row['format_instruction']} ", 1), 
        axis=1
    )
    
    print(f"Starting LLM rewriting for {len(df_augmentation)} augmented training records...")
    # NOTE: To test with a smaller slice, uncomment the next line:
    # df_augmentation = df_augmentation.head(10)
    
    df_rewritten = await process_batch(df_augmentation, concurrency=10)
    
    df_rewritten["target_text"] = df_rewritten["rewritten_target_text"]
    df_rewritten.drop(columns=["rewritten_target_text", "format_instruction"], inplace=True)
    
    df_final_train = pd.concat([df_baseline, df_rewritten], ignore_index=True)
    df_final_train = df_final_train.sample(frac=1.0, random_state=42).reset_index(drop=True)
    return df_final_train

def build_eval_split(split_name: str):
    print(f"Preparing {split_name} split...")
    df = load_and_standardize(split_name)
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    return df

async def main():
    # Create the output directory
    os.makedirs("sft_dataset", exist_ok=True)
    
    # 1. Validation Split
    df_val = build_eval_split("val")
    val_path = "sft_dataset/val.jsonl"
    df_val[["source_text", "target_text"]].to_json(val_path, orient="records", lines=True, force_ascii=False)
    print(f"Saved {val_path} with shape {df_val.shape}")

    # 2. Test Split
    df_test = build_eval_split("test")
    test_path = "sft_dataset/test.jsonl"
    df_test[["source_text", "target_text"]].to_json(test_path, orient="records", lines=True, force_ascii=False)
    print(f"Saved {test_path} with shape {df_test.shape}")
    
    # 3. Train Split (with LLM augmentation)
    df_train = await build_train_split()
    train_path = "sft_dataset/train.jsonl"
    df_train[["source_text", "target_text"]].to_json(train_path, orient="records", lines=True, force_ascii=False)
    print(f"Saved {train_path} with shape {df_train.shape}")
    
    print("\nDataset generation complete! All files saved in the 'sft_dataset/' directory.")

if __name__ == "__main__":
    asyncio.run(main())
