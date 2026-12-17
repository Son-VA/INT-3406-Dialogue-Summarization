# Bảng 2: So sánh các hệ thống trên tập test SAMSum (819 hội thoại)

- ROUGE: gói `rouge_score` (`use_stemmer=True`), cột R-L là `rougeLsum` (F1 x 100, Bootstrap mid).
- BERTScore: `roberta-large`, không rescale (F1 x 100).
- Độ dài TB: số token tách theo khoảng trắng (tham chiếu TB: 20.02).

| Hệ thống | R-1 | R-2 | R-Lsum | BERTScore F1 (không rescale) | Độ dài TB | Số tham số | Giờ train | Giây/hội thoại | GPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Lead-3 | 31.31 | 8.68 | 28.51 | 86.11 | 23.63 | 0 | 0.00 | 0.0000 | CPU |
| Longest-3 | 32.32 | 10.36 | 28.94 | 86.60 | 40.25 | 0 | 0.00 | 0.0000 | CPU |
| BART-base | 48.79 | 24.13 | 44.68 | 91.46 | 16.30 | 139.4M | 0.26 | 0.0918 | Tesla T4 |
| BART-large | 52.78 | 28.22 | 48.58 | 92.09 | 18.93 | 406.3M | 0.81 | 0.1849 | Tesla T4 |
| S-BART | 49.87 | 24.84 | 45.55 | 91.59 | 17.11 | 180.8M | 3.65 | 0.3122 | Tesla T4 |
| SICK | 52.73 | 27.64 | 48.55 | 92.01 | 21.09 | 406.3M | 5.79 | 0.8924 | 2 x Tesla T4 |
| SICK++ | 52.59 | 27.56 | 48.46 | 92.00 | 20.99 | 406.3M | 6.91 | 0.9017 | 2 x Tesla T4 |
| InstructDS | 55.12 | 31.06 | 51.01 | 92.46 | 19.77 | 2.85B | - | 0.6290 | NVIDIA GeForce RTX 4070 Ti |

- *S-BART dùng bản đại diện với `seed=42` (`predictions/sbart.jsonl`, cùng seed với `BART-base` và `BART-large`)

## Tách ROUGE theo số người nói và độ dài hội thoại

- Số người nói: 2 người (n=626) vs >=3 người (n=193).
- Độ dài hội thoại: <74 từ (n=409) vs >=74 từ (n=410).

| Hệ thống | 2 người nói (R-1 / R-2 / R-Lsum) | >=3 người nói (R-1 / R-2 / R-Lsum) | Hội thoại ngắn (R-1 / R-2 / R-Lsum) | Hội thoại dài (R-1 / R-2 / R-Lsum) |
| --- | --- | --- | --- | --- |
| Lead-3 | 31.20 / 8.65 / 28.53 | 31.66 / 8.76 / 28.49 | 34.84 / 10.43 / 31.52 | 27.78 / 6.93 / 25.52 |
| Longest-3 | 31.91 / 10.01 / 28.77 | 33.63 / 11.44 / 29.39 | 36.47 / 12.57 / 32.61 | 28.17 / 8.13 / 25.24 |
| BART-base | 48.13 / 23.16 / 44.15 | 50.94 / 27.31 / 46.56 | 53.89 / 29.06 / 49.13 | 43.71 / 19.23 / 40.32 |
| BART-large | 52.48 / 27.84 / 48.54 | 53.91 / 29.39 / 48.82 | 57.90 / 32.99 / 53.17 | 47.74 / 23.44 / 44.06 |
| S-BART | 49.50 / 24.36 / 45.24 | 51.04 / 26.36 / 46.63 | 54.65 / 29.61 / 49.63 | 45.08 / 20.06 / 41.52 |
| SICK | 52.14 / 27.08 / 48.15 | 54.80 / 29.44 / 49.80 | 58.13 / 32.88 / 53.42 | 47.41 / 22.41 / 43.67 |
| SICK++ | 52.08 / 27.16 / 48.05 | 54.29 / 28.77 / 49.71 | 57.97 / 32.83 / 53.30 | 47.25 / 22.26 / 43.59 |
| InstructDS | 54.90 / 30.73 / 50.84 | 55.90 / 32.08 / 51.50 | 60.65 / 36.60 / 55.55 | 49.62 / 25.52 / 46.44 |

BERTScore hash: `roberta-large_L17_no-idf_version=0.3.12(hug_trans=4.46.3)`
