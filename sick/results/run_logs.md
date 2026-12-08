# Nhật ký chạy (mẫu chung của nhóm)

| Mô hình | GPU | Giờ train | Epoch | Batch/GPU × GPU × tích luỹ | Seed | Tham số (train / suy luận) | Suy luận (s/hội thoại) | Beam | Khác paper |
|---|---|---|---|---|---|---|---|---|---|
| sick | Tesla T4, Tesla T4 | 5.79 | 19.98 | 4 × 2 × 4 | 516 | 406.3M / 406.3M | 0.8924 | 20 | không |
| sickpp | Tesla T4, Tesla T4 | 6.91 | 19.98 | 4 × 2 × 4 | 516 | 660.4M / 406.3M | 0.9017 | 20 | optimizer adamw_bnb_8bit (paper: Adam) |
