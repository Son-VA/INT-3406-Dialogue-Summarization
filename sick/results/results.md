# Bảng 1: tái hiện (script chấm của paper, bản port)

| Mô hình | Công bố R-1 / R-2 / R-L | Tái hiện R-1 / R-2 / R-Lsum | Chênh lệch | Khác cấu hình paper |
|---|---|---|---|---|
| SICK | 53.04 / 27.60 / 48.49 | 52.73 / 27.64 / 48.55 | -0.31 / +0.04 / +0.06 | không |
| SICK++ | 53.24 / 28.10 / 48.90 | 52.59 / 27.56 / 48.46 | -0.65 / -0.54 / -0.44 | adamw_bnb_8bit |

So với dòng **w/ COMET** của Table 4. R-L trong paper tương ứng với `rougeLsum`; bảng đầy đủ dưới đây báo cả `rougeL` và `rougeLsum`.

# Chi tiết (SAMSum test, 819 hội thoại)

| Mô hình | R-1 | R-2 | R-L | R-Lsum | BERTScore F1 | Độ dài TB (token) |
|---|---|---|---|---|---|---|
| BART-xsum (paper, ‡ tác giả chạy lại) | 52.50 | 27.67 | - | 48.75 | 68.16 | - |
| SICK w/ COMET (paper) | 53.04 | 27.60 | - | 48.49 | 71.61 | - |
| SICK++ w/ COMET (paper) | 53.24 | 28.10 | - | 48.90 | 71.71 | - |
| SICK w/ PARA-COMET (paper) | 53.39 | 28.42 | - | 49.12 | 71.83 | - |
| SICK++ w/ PARA-COMET (paper) | 53.73 | 28.81 | - | 49.50 | 71.92 | - |
| **SICK (nhóm)** | 52.73 | 27.64 | 43.43 | 48.55 | 71.39 | 26.2 |
| **SICK, bỏ commonsense khi suy luận (nhóm)** | 52.26 | 27.59 | 43.45 | 47.92 | 71.13 | 20.7 |
| **SICK++ (nhóm)** | 52.59 | 27.56 | 43.60 | 48.46 | 71.37 | 26.2 |
| **SICK++, bỏ commonsense khi suy luận (nhóm)** | 52.17 | 27.18 | 43.51 | 47.51 | 71.01 | 20.5 |

ROUGE: rouge_score 0.1.2, stemming, câu tách bằng nltk, BootstrapAggregator (mid F1 × 100), tham chiếu đi qua tokenizer và cắt 100 token như src/inference.py gốc. BERTScore: bert-base-uncased, không rescale, F1 trung bình × 100.

# Thời gian và tài nguyên

| Mô hình | GPU | Tham số train | Epoch | Train (giờ) | Phút/epoch | VRAM train rank0 (GB) | Suy luận (s/hội thoại) | VRAM suy luận (GB) | Dừng do hết giờ |
|---|---|---|---|---|---|---|---|---|---|
| SICK | Tesla T4, Tesla T4 | 406M | 20.0 | 5.79 | 13.9 | 10.5 | 0.892 | 10.56 | không |
| SICK++ | Tesla T4, Tesla T4 | 660M | 20.0 | 6.91 | 20.6 | 10.53 | 0.902 | 10.68 | không |
