import os
import asyncio
from dotenv import load_dotenv

load_dotenv()

from openai import AsyncOpenAI

BASE_URL = os.getenv("API_BASE_URL", "https://mkp-api.fptcloud.com")
API_KEY = os.getenv("FPT_KEY")
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen3.6-27B") 

client = AsyncOpenAI(api_key=API_KEY, base_url=BASE_URL)

SYSTEM_PROMPT = """You are an expert Vietnamese linguistic editor. Rewrite the existing Vietnamese summary into the format requested. Rules: 1. Faithfulness: No new facts, no hallucinations. Do not remove core entities. 2. Tone: Maintain original tone (objective for news, action-oriented for how-to). 3. Format: If [ĐỊNH DẠNG: danh sách], output a bulleted/numbered list. If [ĐỊNH DẠNG: đoạn văn], output a single continuous paragraph. 4. Compression: Maintain original word count. 5. Output ONLY the rewritten text without filler."""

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

async def main():
    test_cases = [
        {
            "original": "Thủ tướng Italy Matteo Renzi ngày 19/5 cũng đã gửi lời chia buồn, đồng thời bày tỏ sự đoàn kết với Ai Cập sau vụ máy bay của hãng hàng không Ai Cập mất tích trên Địa Trung Hải.",
            "format": "[ĐỊNH DẠNG: danh sách]"
        },
        {
            "original": "- Anh, Pháp, Hy Lạp và NATO đều đề nghị giúp đỡ Ai Cập.\n- Các nước sẽ hỗ trợ tìm kiếm hộp đen.\n- Các nước cũng sẽ tham gia điều tra nguyên nhân vụ tai nạn thảm khốc.",
            "format": "[ĐỊNH DẠNG: đoạn văn]"
        }
    ]
    
    print(f"Using Model: {MODEL_NAME}")
    print("Running LLM Rewrite Test...\n")
    for i, test in enumerate(test_cases, 1):
        print(f"--- Test Case {i} ---")
        print(f"Original Text: {test['original']}")
        print(f"Format Request: {test['format']}")
        
        rewritten = await rewrite_summary(test['original'], test['format'])
        
        print(f"\nRewritten Result:\n{rewritten}\n")
        print("="*60)

if __name__ == "__main__":
    asyncio.run(main())
