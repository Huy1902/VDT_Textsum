import os
import asyncio
from dotenv import load_dotenv
from openai import AsyncOpenAI

# Load environment variables (API_BASE_URL, FPT_KEY, MODEL_NAME)
load_dotenv()

BASE_URL   = os.getenv("API_BASE_URL", "https://mkp-api.fptcloud.jp")
API_KEY    = os.getenv("FPT_KEY")
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen3-32B")

client = AsyncOpenAI(api_key=API_KEY, base_url=BASE_URL)

async def test_extractive():
    system_prompt = (
        "Bạn là một chuyên gia trích xuất thông tin. "
        "Nhiệm vụ của bạn là trích xuất nguyên văn các câu hoặc đoạn chứa thông tin quan trọng nhất "
        "từ văn bản gốc (Extractive Summarization/Extraction). KHÔNG được tự viết lại hoặc thay đổi từ ngữ. ÍT HƠN 3 câu."
        "Hãy xuất các câu bạn trích xuất vào trong thẻ <extracted>."
    )
    
    # Sample text for testing
    text = (
        "Trí tuệ nhân tạo (AI) đang phát triển mạnh mẽ và trở thành xu hướng công nghệ cốt lõi trên toàn thế giới. "
        "Tại Việt Nam, nhiều doanh nghiệp lớn cũng đang đẩy mạnh ứng dụng AI vào tự động hóa sản xuất và tối ưu hóa kinh doanh. "
        "Theo một báo cáo đánh giá thị trường mới đây, mức đầu tư cho AI tại thị trường trong nước đã tăng 30% so với cùng kỳ năm ngoái. "
        "Bên cạnh đó, Chính phủ cũng đã ban hành nhiều chính sách thiết thực nhằm thúc đẩy sự phát triển và ứng dụng an toàn của công nghệ này."
    )
    
    user_prompt = f"Hãy trích xuất các thông tin quan trọng nhất từ văn bản sau:\n\n{text}"
    
    print(f"Testing Extractive Model using {MODEL_NAME} API at {BASE_URL}")
    print("-" * 50)
    print(f"Input text:\n{text}")
    print("-" * 50)
    
    try:
        response = await client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,  # Low temperature is typically better for extractive tasks
            max_tokens=1024,
        )
        
        result = response.choices[0].message.content
        print("API Response:\n")
        print(result)
        
    except Exception as e:
        print(f"An error occurred while calling the API: {e}")

if __name__ == "__main__":
    asyncio.run(test_extractive())
