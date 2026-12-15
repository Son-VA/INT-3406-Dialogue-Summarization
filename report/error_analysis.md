# Kết quả phân tích lỗi (SAMSum)

## 1. Độ đồng thuận hiệu chuẩn (Calibration)

- Tập hiệu chuẩn: 10 hội thoại test (40 bản tóm tắt, 4 mô hình/hội thoại), 4 người chấm độc lập (`1` Huy, `2` Linh, `3` Sơn, `4` Phát).
- Fleiss' kappa (4 người): `0.6261` (mức đồng thuận khá / Substantial theo thang Landis & Koch).

| Cặp người chấm | Cohen's kappa |
| --- | ---: |
| Huy (1) - Linh (2) | 0.5423 |
| Huy (1) - Sơn (3) | 0.7225 |
| Huy (1) - Phát (4) | 0.5556 |
| Linh (2) - Sơn (3) | 0.6082 |
| Linh (2) - Phát (4) | 0.5394 |
| Sơn (3) - Phát (4) | 0.7938 |

## 2. Phân bố và tỷ lệ lỗi theo mô hình (40 hội thoại chính thức, 160 lượt gán nhãn)

Ghi chú: một bản tóm tắt có thể mang nhiều nhãn lỗi cùng lúc, nên tổng số nhãn lỗi của một mô hình có thể lớn hơn số hội thoại có lỗi. Tỷ lệ phần trăm tính trên 40 hội thoại của mỗi mô hình.

| Mô hình | missing_info | hallucination | wrong_speaker | contradiction | redundancy | no_error | Có ít nhất 1 lỗi | Tổng nhãn lỗi |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BART-large | 25 (62.5%) | 6 (15.0%) | 4 (10.0%) | 2 (5.0%) | 1 (2.5%) | 10 (25.0%) | 30 (75.0%) | 38 |
| S-BART | 25 (62.5%) | 10 (25.0%) | 11 (27.5%) | 4 (10.0%) | 1 (2.5%) | 6 (15.0%) | 34 (85.0%) | 51 |
| SICK | 15 (37.5%) | 8 (20.0%) | 3 (7.5%) | 3 (7.5%) | 0 (0.0%) | 16 (40.0%) | 24 (60.0%) | 29 |
| InstructDS | 19 (47.5%) | 3 (7.5%) | 0 (0.0%) | 4 (10.0%) | 0 (0.0%) | 17 (42.5%) | 23 (57.5%) | 26 |
