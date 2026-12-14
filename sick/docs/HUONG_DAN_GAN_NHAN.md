# Hướng dẫn gán nhãn lỗi

## 1. Tổng quan

Mỗi dòng trong file là một hội thoại, gồm:
- `dialogue`: hội thoại gốc.
- `reference`: tóm tắt tham chiếu.
- `model_1` đến `model_4`: 4 bản tóm tắt của 4 mô hình, đã ẩn tên và đảo thứ tự.

Đọc hội thoại, rồi điền nhãn lỗi cho từng bản tóm tắt vào ô tương ứng `label_1` đến `label_4`.

## 2. Nhãn lỗi

| Mã nhãn | Loại lỗi | Ý nghĩa |
|---|---|---|
| `missing_info` | Thiếu thông tin chính | Bỏ sót quyết định, kế hoạch, yêu cầu, câu trả lời, giờ,... |
| `hallucination` | Thêm thông tin không có | Thêm chi tiết mà hội thoại không nói và không suy ra chắc chắn được |
| `wrong_speaker` | Sai người nói / tham chiếu | Gán lời nói, hành động cho sai người |
| `contradiction` | Sai suy luận / phủ định | Nói ngược hội thoại: đảo phủ định, sai nguyên nhân, sai giờ hoặc số lượng |
| `redundancy` | Lặp thừa | Lặp một ý hoặc cụm từ mà không thêm nghĩa |
| `no_error` | Không lỗi | Không có lỗi nào ở trên |
