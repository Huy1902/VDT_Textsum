from openai import OpenAI
from pprint import pprint
import os
from dotenv import load_dotenv

load_dotenv()

BASE_URL = "https://mkp-api.fptcloud.com"
API_KEY = os.getenv("FPT_KEY")
MODEL_NAME = ["gpt-oss-120b", "gpt-oss-20b", "Qwen3-32B", "Qwen3.6-27B", "SaoLa3.1-medium", "Llama-3.3-70B-Instruct"]

client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

response = client.chat.completions.create(
    model=MODEL_NAME[5],
    messages=[
        {
            'role': 'user',
            'content': """
    "Những ngày gần đây , " Bà Tân Vlog " trở thành một trong những cụm từ được tìm kiếm nhiều nhất trên mạng xã hội . Những clip nấu ăn của người phụ nữ tên Tân được chia sẻ rầm rộ , thậm chí nhiều bạn trẻ còn gọi bà là " thần tượng " mới . Theo tìm hiểu của Tuổi Trẻ Online , bà Tân tên đầy đủ là Nguyễn Thị Tân ( 58 tuổi ) , hiện ở thôn Chùa , xã Xuân Hương , huyện Lạng Giang , tỉnh Bắc Giang . Bà Tân có hai người con trai , chồng bà đã mất vì bệnh hiểm nghèo . Trên các tài khoản mạng xã hội của mình , bà Tân giới thiệu bà nặng 32 kg và cao 1 m 1 . Theo dõi các clip nấu ăn của bà Tân , dễ dàng nhận thấy mọi thứ từ bối cảnh , góc quay đến các dụng cụ đều khá thô sơ . Nội dung cũng chỉ xoay quanh việc nấu các món ăn như bình thường nhưng ở dạng " siêu to khổng lồ " như làm thau hoa quả dầm khổng lồ , nướng 200 xúc xích , nướng 100 đùi gà cay , pha bình trà sữa 60 lít hay làm nồi lẩu ... siêu cay khổng lồ . Dẫu vậy , kết quả thu được là những con số về lượt xem lên tới hàng triệu . Chỉ sau 20 ngày ra mắt video đầu tiên , kênh Bà Tân Vlog đã nhận về hơn 1 triệu người đăng ký . Trang cá nhân của người phụ nữ 58 tuổi này cũng thu hút hơn 300.000 người theo dõi . Theo Social Blade - trang số liệu thống kê mạng xã hội uy tín hàng đầu thế giới , Bà Tân Vlog cũng lọt vào top 3 kênh Youtube có số lượng người đăng ký theo dõi tăng nhanh nhất thế giới trong 24 giờ . Điểm đặc biệt tạo nên sức hút của những clip này chính sự cộng hưởng giữa hình thức clip thô sơ cùng phong cách mộc mạc , giản dị của bà Tân qua những câu nói hết sức đáng yêu như " Xin chào các cháu ! Chào mừng các cháu trở lại với kênh bà Tân Vlog " , " Cuộc đời bà 60 nồi bánh chưng " hay " Các cháu thấy bà có ngầu không ? Chia sẻ về lý do đăng ký theo dõi kênh Youtube của bà Tân , bạn Hoàng Nhi - một nhân viên văn phòng tại TP. HCM cho biết : " Tôi thích cách nói chuyện mộc mạc như thể nghĩ gì nói đó của bà Tân , một người phụ nữ có vóc dáng nhỏ bẻ và tuổi cũng đã xế chiều nhưng chỉ thích làm những món khổng lồ . Xem các clip nấu ăn của bà tự nhiên tôi cảm thấy thoải mái , thậm chí còn bật cười nhiều lần " . Sau sự thành công của Bà Tân Vlog , các kênh có nội dung tương tự mọc lên như nấm . Hàng loạt kênh ăn theo như Bà Đường Vlogs , Bà Tâm Vlog , Bà Sáu Vlog , Bà Vân Vlogs ... nhưng không có bà nào tạo được sức lan toả mạnh mẽ như bà Tân đã làm được .  Bà Tân cùng hai con trai - Ảnh : FBNV . Người đứng sau sự thành công của kênh Youtube Bà Tân Vlog chính là con trai đầu của bà , tên Nguyễn Văn Hưng ( SN 1992 ) . Anh chàng có một niềm đam mê với công việc làm nội dung đưa lên Youtube và muốn mẹ cùng làm cho đỡ vất vả - Ảnh : FBNV . Nếu bật chế độ kiếm tiền , kênh Bà Tân Vlog có thể đạt được Estimated monthly earnings ( khoảng thu nhập hàng tháng của kênh ) từ 19.000 - 306.000 USD - Ảnh chụp màn hình"
    Tóm tắt tin tức này theo định dạng json với các nhãn là "chủ đề", "thực thể", "nội dung"
            """
        }
    ],
    temperature=1,
    max_tokens=1024,
    top_p=1,
    # top_k=40,
    presence_penalty=0,
    frequency_penalty=0,
    stream=True
)

for chunk in response:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)