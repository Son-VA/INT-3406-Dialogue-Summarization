# Bảng 1: Kết quả tái hiện từng paper (script gốc của paper)

| Mô hình | Backbone | Công bố (R-1 / R-2 / R-L) | Tái hiện (R-1 / R-2 / R-L) | Chênh lệch (R-1 / R-2 / R-L) | Nguyên nhân |
| --- | --- | --- | --- | --- | --- |
| S-BART | BART-base | 46.07 / 22.60 / 45.00 | 45.51 / 22.41 / 44.37 | -0.56 / -0.19 / -0.63 | Tự dựng lại đồ thị CoreNLP và STAC (link Drive tác giả không còn file); lấy trung bình 3 seed (42, 789, 67) |
| SICK | BART-large-xsum | 53.04 / 27.60 / 48.49 | 52.73 / 27.64 / 48.55 | -0.31 / +0.04 / +0.06 | |
| SICK++ | BART-large-xsum | 53.24 / 28.10 / 48.90 | 52.59 / 27.56 / 48.46 | -0.65 / -0.54 / -0.44 | |
| InstructDS | Flan-T5-XL | 55.30 / 31.30 / 46.70 | 54.85 / 30.53 / 46.06 | -0.45 / -0.77 / -0.64 | Huấn luyện lại ở bf16, tác giả dùng fp32 |
