# INT-3406: Tóm tắt hội thoại trên SAMSum

Tái hiện và so sánh S-BART (NAACL 2021), SICK / SICK++ (COLING 2022), InstructDS (EMNLP 2023) cùng các baseline trên tập dữ liệu SAMSum.

## Cấu trúc thư mục

```text
.
├── baselines/          # Lead-3, Longest-3, BART-base và BART-large
├── sbart/              # S-BART
├── sick/               # SICK / SICK++
├── instructds/         # InstructDS
├── data/samsum/        # Bộ dữ liệu SAMSum cục bộ (trong .gitignore)
├── eval/               # Chấm điểm chung, phân tích lỗi và consensus
├── predictions/        # Kết quả dự đoán <model>.jsonl và <model>.meta.json
├── demo/               # Demo Gradio
└── report/             # Bảng kết quả
```

## Dữ liệu SAMSum

Mọi mô hình dùng chung bản SAMSum gốc từ arXiv (`corpus.7z`). Đặt 3 file `train.jsonl`, `validation.jsonl`, `test.jsonl` vào `data/samsum/` (thư mục `data/` nằm trong `.gitignore`, không commit lên Git), hoặc truyền đường dẫn riêng bằng `--test` / `--samsum_dir`. SHA256 bên dưới tính theo định dạng xuống dòng LF:

| Tập | Số mẫu | Ghi chú | SHA256 |
| --- | ---: | --- | --- |
| `train.jsonl` | 14.732 | 1 hội thoại rỗng (`id=13828807`) | `86941cc00f67f59ea6f68290df34152f51fdcf545056ab7e6dfc4ea9e9c407bc` |
| `validation.jsonl` | 818 | | `0c72c0a12da3f4e7544abe3caf4f206555713160d94d25802e7ca0eb43de3e0b` |
| `test.jsonl` | 819 | | `bac9728a3f358493da3b2ca075f381e638702e278cf6ad057685aadaffaf78b5` |

## Quy ước file kết quả

Mỗi mô hình lưu hai file trong `predictions/`:

1. `predictions/<model>.jsonl`: đủ 819 dòng khớp `id` tập test, mỗi dòng dạng:
   ```json
   {"id": "13862856", "summary": "Hannah needs Betty's number and Amanda tells her to ask Larry."}
   ```
2. `predictions/<model>.meta.json`: cùng dạng với `predictions/lead3.meta.json`.

Tên file của 8 hệ thống trong Bảng 2: `lead3`, `longest3`, `bart_base`, `bart_large`, `sbart`, `sick`, `sickpp`, `instructds`. Mỗi paper có thêm kết quả từ script gốc (Bảng 1) và file `CHANGES.md`.

## Cài đặt và chạy

```bash
pip install -r requirements.txt
```

Baseline trích xuất (Lead-3, Longest-3):

```bash
python baselines/extractive.py
```

Baseline BART-base và BART-large (GPU, hoặc chạy trên Kaggle bằng `baselines/bart_kaggle.ipynb`):

```bash
python baselines/train_bart.py --model_name facebook/bart-base --out_name bart_base --batch_size 8 --grad_accum 4 --eval_batch_size 16
python baselines/train_bart.py --model_name facebook/bart-large --out_name bart_large --batch_size 4 --grad_accum 8 --eval_batch_size 8

# Chỉ suy luận từ checkpoint có sẵn
python baselines/train_bart.py --model_name <checkpoint> --out_name bart_large --eval_only
```

Đánh giá thống nhất và xuất Bảng 2:

```bash
python eval/evaluate.py --sanity_check
python eval/evaluate.py --pred predictions/lead3.jsonl --skip_bertscore
python eval/evaluate.py --all --out_table report/table2_comparison.md
```

Tạo bảng phân tích lỗi, tính kappa và mở khóa kết quả (lưu khóa ở thư mục riêng ngoài repo và tách khỏi thư mục CSV gửi người chấm):

```bash
python eval/make_error_sheet.py build \
  --preds BART-large=predictions/bart_large.jsonl S-BART=predictions/sbart.jsonl SICK=predictions/sick.jsonl InstructDS=predictions/instructds.jsonl \
  --out_dir ../error_sheets \
  --key_out ../error_key.json

python eval/make_error_sheet.py kappa --calib_csvs ../error_sheets/calib_1.csv ../error_sheets/calib_2.csv ../error_sheets/calib_3.csv ../error_sheets/calib_4.csv
python eval/make_error_sheet.py unblind --labeled_csv ../error_sheets/main_100.csv --key ../error_key.json
```

Chọn theo đồng thuận giữa các mô hình:

```bash
python eval/consensus.py --preds predictions/sbart.jsonl predictions/sick.jsonl predictions/instructds.jsonl --metric rouge1 --out predictions/consensus.jsonl
```

Demo Gradio:

```bash
python demo/app.py
python demo/app.py --bart_model runs/bart_large/best --instructds_model binwang/InstructDS --share
```
