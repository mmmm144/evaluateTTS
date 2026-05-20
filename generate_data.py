import json
import os

def generate_evaluation_texts():
    texts = [
        # 1. Short (5)
        {"id": "short_01", "text": "Xin chào, bạn khỏe không?", "category": "short", "difficulty": "easy"},
        {"id": "short_02", "text": "Hôm nay trời rất đẹp.", "category": "short", "difficulty": "easy"},
        {"id": "short_03", "text": "Tôi đang làm việc.", "category": "short", "difficulty": "easy"},
        {"id": "short_04", "text": "Cảm ơn bạn rất nhiều.", "category": "short", "difficulty": "easy"},
        {"id": "short_05", "text": "Tạm biệt và hẹn gặp lại.", "category": "short", "difficulty": "easy"},
        
        # 2. Long (5)
        {"id": "long_01", "text": "Nghiên cứu khoa học không chỉ là việc tìm kiếm tri thức mới mà còn là quá trình kiểm chứng và áp dụng những kiến thức đó vào thực tiễn cuộc sống nhằm giải quyết các vấn đề cấp bách của nhân loại.", "category": "long", "difficulty": "medium"},
        {"id": "long_02", "text": "Sự phát triển nhanh chóng của trí tuệ nhân tạo đang mang lại nhiều cơ hội nhưng đồng thời cũng đặt ra không ít thách thức về mặt đạo đức, pháp lý và bảo mật thông tin trong thời đại số.", "category": "long", "difficulty": "medium"},
        {"id": "long_03", "text": "Mặc dù đã có những bước tiến đáng kể trong việc cải thiện cơ sở hạ tầng giao thông, tình trạng ùn tắc vào giờ cao điểm tại các đô thị lớn vẫn là một bài toán nan giải cần sự phối hợp đồng bộ từ nhiều phía.", "category": "long", "difficulty": "medium"},
        {"id": "long_04", "text": "Bảo vệ môi trường không chỉ là trách nhiệm của riêng một cá nhân hay tổ chức nào mà là nhiệm vụ chung của toàn xã hội để hướng tới một tương lai phát triển bền vững cho thế hệ mai sau.", "category": "long", "difficulty": "medium"},
        {"id": "long_05", "text": "Văn học dân gian Việt Nam với những câu ca dao, tục ngữ và truyền thuyết không chỉ phản ánh đời sống vật chất mà còn thể hiện phong phú đời sống tinh thần của ông cha ta qua bao thế hệ.", "category": "long", "difficulty": "medium"},
        
        # 3. Difficult Pronunciation (8)
        {"id": "diff_01", "text": "Lúa nếp là lúa nếp làng, lúa lên lớp lớp lòng nàng lâng lâng.", "category": "difficult_pronunciation", "difficulty": "hard"},
        {"id": "diff_02", "text": "Ông Bụt ở chùa Bùi cầm bùa đuổi chuột.", "category": "difficult_pronunciation", "difficulty": "hard"},
        {"id": "diff_03", "text": "Con cá mòi béo để gốc quéo cho mèo đói ăn.", "category": "difficult_pronunciation", "difficulty": "hard"},
        {"id": "diff_04", "text": "Lúc nào lên núi lấy nứa về làm lán nên lưu ý nước lũ.", "category": "difficult_pronunciation", "difficulty": "hard"},
        {"id": "diff_05", "text": "Nồi đồng nấu ốc, nồi đất nấu ếch.", "category": "difficult_pronunciation", "difficulty": "hard"},
        {"id": "diff_06", "text": "Buổi trưa ăn bưởi chua.", "category": "difficult_pronunciation", "difficulty": "hard"},
        {"id": "diff_07", "text": "Con lươn nó luồn qua lườn em.", "category": "difficult_pronunciation", "difficulty": "hard"},
        {"id": "diff_08", "text": "Giặt khăn xanh, vắt cành chanh.", "category": "difficult_pronunciation", "difficulty": "hard"},
        
        # 4. Numbers (6)
        {"id": "num_01", "text": "Số điện thoại của tôi là 0987 654 321.", "category": "numbers", "difficulty": "medium"},
        {"id": "num_02", "text": "Giá của sản phẩm này là 1.250.000 đồng.", "category": "numbers", "difficulty": "medium"},
        {"id": "num_03", "text": "Dân số Việt Nam năm 2023 ước tính khoảng 100,3 triệu người.", "category": "numbers", "difficulty": "medium"},
        {"id": "num_04", "text": "Nhiệt độ hôm nay dao động từ 25 đến 32 độ C.", "category": "numbers", "difficulty": "medium"},
        {"id": "num_05", "text": "Tỷ lệ lạm phát năm ngoái là 3,14%.", "category": "numbers", "difficulty": "medium"},
        {"id": "num_06", "text": "Tôi sinh ngày 15 tháng 8 năm 1999.", "category": "numbers", "difficulty": "medium"},
        
        # 5. English mixed (6)
        {"id": "eng_01", "text": "Mô hình AI này được train trên dataset rất lớn.", "category": "english_mixed", "difficulty": "hard"},
        {"id": "eng_02", "text": "Bạn nhớ submit report trước deadline vào thứ Sáu nhé.", "category": "english_mixed", "difficulty": "medium"},
        {"id": "eng_03", "text": "Dự án blockchain này đang gọi vốn vòng seed round.", "category": "english_mixed", "difficulty": "medium"},
        {"id": "eng_04", "text": "Website bị lỗi 404 Not Found khi truy cập.", "category": "english_mixed", "difficulty": "hard"},
        {"id": "eng_05", "text": "Chúng ta cần setup lại router wifi ở phòng meeting.", "category": "english_mixed", "difficulty": "medium"},
        {"id": "eng_06", "text": "Framework ReactJS rất phổ biến trong giới frontend developer.", "category": "english_mixed", "difficulty": "hard"},
        
        # 6. Punctuation / Emotion (6)
        {"id": "punc_01", "text": "Trời ơi! Sao lại xảy ra chuyện này?", "category": "emotion", "difficulty": "medium"},
        {"id": "punc_02", "text": "Bạn đã ăn cơm chưa? Nhớ ăn uống đầy đủ nhé!", "category": "emotion", "difficulty": "medium"},
        {"id": "punc_03", "text": "Tôi... tôi không biết phải nói gì nữa...", "category": "emotion", "difficulty": "hard"},
        {"id": "punc_04", "text": "Dừng lại ngay! Hành động đó vô cùng nguy hiểm.", "category": "emotion", "difficulty": "medium"},
        {"id": "punc_05", "text": "Ồ, tuyệt vời quá! Thật không thể tin được.", "category": "emotion", "difficulty": "medium"},
        {"id": "punc_06", "text": "Ai sẽ là người chịu trách nhiệm cho vấn đề này?", "category": "emotion", "difficulty": "medium"},
        
        # 7. Vietnamese Tones (6)
        {"id": "tone_01", "text": "Má má mua mạ mà ma mắng.", "category": "vietnamese_tones", "difficulty": "hard"},
        {"id": "tone_02", "text": "Kỷ kỷ kỳ kỳ kỹ kỹ ký ký cày cấy.", "category": "vietnamese_tones", "difficulty": "hard"},
        {"id": "tone_03", "text": "Sự dũng mãnh của những dũng sĩ thật vĩ đại.", "category": "vietnamese_tones", "difficulty": "medium"},
        {"id": "tone_04", "text": "Mưa xối xả làm ngã những cây sả trong vườn nhà bã.", "category": "vietnamese_tones", "difficulty": "hard"},
        {"id": "tone_05", "text": "Ông Lãnh mua lãnh ở lãnh sự quán.", "category": "vietnamese_tones", "difficulty": "hard"},
        {"id": "tone_06", "text": "Mảng mây mỏng lững lờ trôi ngang ngọn núi.", "category": "vietnamese_tones", "difficulty": "medium"},
        
        # 8. Proper Nouns (5)
        {"id": "noun_01", "text": "Thành phố Hồ Chí Minh là trung tâm kinh tế lớn nhất cả nước.", "category": "proper_nouns", "difficulty": "easy"},
        {"id": "noun_02", "text": "Đèo Hải Vân nối liền hai tỉnh Thừa Thiên Huế và Đà Nẵng.", "category": "proper_nouns", "difficulty": "medium"},
        {"id": "noun_03", "text": "Nhà văn Nam Cao tên thật là Trần Hữu Tri.", "category": "proper_nouns", "difficulty": "medium"},
        {"id": "noun_04", "text": "Tập đoàn Vingroup vừa ra mắt mẫu xe VinFast mới.", "category": "proper_nouns", "difficulty": "medium"},
        {"id": "noun_05", "text": "Sông Mê Kông chảy qua nhiều quốc gia Đông Nam Á.", "category": "proper_nouns", "difficulty": "medium"},
        
        # 9. Long-form paragraph (3)
        {"id": "para_01", "text": "Sáng nay, tôi thức dậy sớm hơn thường lệ. Không khí trong lành của buổi ban mai khiến tâm hồn tôi trở nên thư thái. Tôi quyết định đi dạo quanh công viên gần nhà, ngắm nhìn những giọt sương còn đọng trên lá và lắng nghe tiếng chim hót ríu rít. Quả là một khởi đầu tuyệt vời cho một ngày mới đầy năng lượng.", "category": "paragraph", "difficulty": "hard"},
        {"id": "para_02", "text": "Hội An, một đô thị cổ nằm ở hạ lưu sông Thu Bồn, thuộc vùng đồng bằng ven biển tỉnh Quảng Nam, cách thành phố Đà Nẵng khoảng 30 km về phía Nam. Nơi đây từng là một thương cảng quốc tế sầm uất, nơi gặp gỡ của những thuyền buôn Nhật Bản, Trung Quốc và phương Tây trong suốt thế kỷ 17 và 18. Đến nay, Hội An vẫn bảo tồn gần như nguyên trạng một quần thể di tích kiến trúc cổ.", "category": "paragraph", "difficulty": "hard"},
        {"id": "para_03", "text": "Bão Yagi, một trong những cơn bão mạnh nhất thập kỷ, đã đổ bộ vào khu vực ven biển với sức gió giật trên cấp 12. Chính quyền địa phương đã nhanh chóng sơ tán hàng ngàn hộ dân ra khỏi vùng nguy hiểm, đồng thời triển khai lực lượng cứu hộ túc trực 24/24. Dù thiệt hại về tài sản là không nhỏ, nhưng rất may mắn không có thương vong nào về người được ghi nhận.", "category": "paragraph", "difficulty": "hard"}
    ]
    
    with open('evaluation_texts.json', 'w', encoding='utf-8') as f:
        json.dump(texts, f, ensure_ascii=False, indent=4)
    print(f"Đã tạo evaluation_texts.json với {len(texts)} câu.")

if __name__ == '__main__':
    generate_evaluation_texts()
