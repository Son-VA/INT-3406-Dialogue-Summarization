# Kết quả cải tiến: Chọn theo đồng thuận (Consensus)

Chọn từ 3 mô hình `S-BART`, `SICK`, `InstructDS` bản tóm tắt có tổng độ tương đồng lớn nhất với 2 bản còn lại trên tập test SAMSum (819 hội thoại). Chấm bằng cùng script chung `eval/evaluate.py` (`rouge_score` stemming, `rougeLsum` Bootstrap mid, BERTScore `roberta-large` không rescale).

## 1. So sánh với 3 mô hình thành phần

| Hệ thống | R-1 | R-2 | R-Lsum | BERTScore F1 | Độ dài TB | Tỷ lệ chọn (S-BART / SICK / InstructDS) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| S-BART | 49.87 | 24.84 | 45.55 | 91.59 | 17.11 | - |
| SICK | 52.73 | 27.64 | 48.55 | 92.01 | 21.09 | - |
| InstructDS | 55.12 | 31.06 | 51.01 | 92.46 | 19.77 | - |
| Consensus (ROUGE-1) | 54.65 | 29.70 | 50.23 | 92.29 | 19.85 | 196 (23.9%) / 330 (40.3%) / 293 (35.8%) |
| Consensus (BERTScore) | 54.47 | 29.95 | 50.35 | 92.38 | 19.52 | 181 (22.1%) / 333 (40.7%) / 305 (37.2%) |

Chênh lệch so với mô hình đơn tốt nhất (`InstructDS`):

- `Consensus (ROUGE-1)`: R-1 `-0.47`, R-2 `-1.36`, R-Lsum `-0.78`, BERTScore F1 `-0.17`.
- `Consensus (BERTScore)`: R-1 `-0.65`, R-2 `-1.11`, R-Lsum `-0.66`, BERTScore F1 `-0.08`.

## 2. Tách ROUGE theo số người nói và độ dài hội thoại

| Hệ thống | 2 người nói (R-1 / R-2 / R-Lsum) | >=3 người nói (R-1 / R-2 / R-Lsum) | Hội thoại ngắn (R-1 / R-2 / R-Lsum) | Hội thoại dài (R-1 / R-2 / R-Lsum) |
| --- | --- | --- | --- | --- |
| InstructDS | 54.90 / 30.73 / 50.84 | 55.90 / 32.08 / 51.50 | 60.65 / 36.60 / 55.55 | 49.62 / 25.52 / 46.44 |
| Consensus (ROUGE-1) | 54.26 / 29.43 / 49.97 | 56.07 / 30.53 / 51.10 | 59.80 / 34.69 / 54.59 | 49.59 / 24.71 / 45.89 |
| Consensus (BERTScore) | 54.08 / 29.43 / 50.03 | 55.80 / 31.48 / 51.47 | 59.59 / 35.16 / 54.96 | 49.39 / 24.68 / 45.78 |

BERTScore hash: `roberta-large_L17_no-idf_version=0.3.12(hug_trans=4.57.6)` (kiểm chứng `InstructDS` đạt đúng `92.46` khớp Bảng 2).
