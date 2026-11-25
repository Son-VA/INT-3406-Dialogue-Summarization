# INT-3406: Tóm tắt hội thoại trên tập dữ liệu SAMSum

Bài tập lớn môn Xử lý ngôn ngữ tự nhiên (INT-3406): tái hiện và so sánh thống nhất ba phương pháp tóm tắt hội thoại **S-BART** (NAACL 2021), **SICK / SICK++** (COLING 2022) và **InstructDS** (EMNLP 2023) cùng các baseline chuẩn trên bộ dữ liệu **SAMSum**.

## Cấu trúc thư mục

```text
.
├── baselines/          # Baseline trích xuất (Lead-3, Longest-3) và fine-tune BART-base / BART-large (D)
├── sbart/              # Tái hiện S-BART (A)
├── sick/               # Tái hiện SICK / SICK++ và bản SAMSum chuẩn (B)
├── instructds/         # Tái hiện InstructDS (C)
├── eval/               # Script chấm điểm chung, tạo bảng phân tích lỗi, chọn theo đồng thuận (D)
├── predictions/        # Đầu ra dự đoán thống nhất <model>.jsonl và nhật ký chạy <model>.meta.json
├── demo/               # Ứng dụng demo Gradio so sánh các mô hình (D)
└── report/             # Bảng kết quả, dàn ý báo cáo và mẫu nhật ký chạy
```

## Bộ dữ liệu SAMSum dùng chung

Cả nhóm thống nhất dùng chung một bản SAMSum gốc từ arXiv (`corpus.7z`) đã lưu tại `sick/data/samsum/` để đảm bảo mọi mô hình cùng số lượng mẫu và khớp chính xác `id`:

| Tập dữ liệu | Số hội thoại | Ghi chú | SHA256 |
| --- | ---: | --- | --- |
| `train.jsonl` | 14.732 | Có 1 hội thoại rỗng (`id=13828807`) | `8a3d0322b0acce1f951f111aba156883e1f518a5686d8eaae22838ef890e3992` |
| `validation.jsonl` | 818 | Không có hội thoại rỗng | `0221867dc6fdb80c311ad5f3e5b4a8c9e7d74b100af7001069002709721cc8ed` |
| `test.jsonl` | 819 | Tập kiểm thử chấm Bảng 2 | `3593cb7847f147bd3f1ece2dd1545c980727c6a29dd09ecefb286a645bedaf47` |

## Quy ước nộp kết quả cho bảng so sánh chung (Bảng 2)

Mỗi mô hình nộp 2 file vào thư mục `predictions/`:

1. `predictions/<model>.jsonl`: đủ đúng **819 dòng** tương ứng tập `test.jsonl`, mỗi dòng là một đối tượng JSON gồm `id` và `summary`:
   ```json
   {"id": "13862856", "summary": "Hannah needs Betty's number and Amanda tells her to ask Larry."}
   ```
2. `predictions/<model>.meta.json`: nhật ký chạy theo mẫu tại `report/run_log_template.json` (loại GPU, số tham số, số giờ huấn luyện, số giây suy luận mỗi hội thoại, batch size, seed, ghi chú nếu thu nhỏ hoặc dùng checkpoint công bố).

Tên file chuẩn cho 8 hệ thống trong Bảng 2:
`lead3`, `longest3`, `bart_base`, `bart_large`, `sbart`, `sick`, `sickpp`, `instructds`.

Ngoài ra, thành viên phụ trách từng paper nộp thêm kết quả chấm từ script của chính paper (để điền Bảng 1) và file `CHANGES.md` liệt kê các thay đổi trong repo gốc.

## Cài đặt và chạy nhanh phần dùng chung (D)

```bash
pip install -r requirements.txt
```

### 1. Chạy baseline trích xuất (Lead-3, Longest-3)

```bash
python baselines/extractive.py
```

### 2. Chạy baseline BART-base và BART-large (trên GPU Kaggle/Colab)

```bash
# Fine-tune BART-base
python baselines/train_bart.py --model_name facebook/bart-base --out_name bart_base --batch_size 8 --grad_accum 4

# Fine-tune BART-large
python baselines/train_bart.py --model_name facebook/bart-large --out_name bart_large --batch_size 4 --grad_accum 8

# Bước lùi: chỉ suy luận từ checkpoint BART đã fine-tune trên SAMSum
python baselines/train_bart.py --model_name <hf-checkpoint-id> --out_name bart_large --eval_only
```

Có thể mở `baselines/bart_kaggle.ipynb` trên Kaggle (Accelerator: GPU T4 x2, Internet: On) để chạy nền bằng *Save & Run All*.

### 3. Chấm điểm thống nhất và sinh Bảng 2

```bash
# Kiểm tra sanity check (tham chiếu so với chính nó phải ra 100.00)
python eval/evaluate.py --sanity_check

# Chấm một mô hình cụ thể (thêm --skip_bertscore nếu chạy nhanh trên CPU)
python eval/evaluate.py --pred predictions/lead3.jsonl --skip_bertscore

# Chấm toàn bộ file trong predictions/ và cập nhật report/table2_comparison.md
python eval/evaluate.py --all --out_table report/table2_comparison.md
```

### 4. Tạo bảng phân tích lỗi mù (100 hội thoại + 20 hiệu chỉnh)

```bash
python eval/make_error_sheet.py build \
  --preds BART-large=predictions/bart_large.jsonl \
          S-BART=predictions/sbart.jsonl \
          SICK=predictions/sick.jsonl \
          InstructDS=predictions/instructds.jsonl \
  --out_dir eval/error_analysis
```

### 5. Cải tiến chọn theo đồng thuận (Consensus)

```bash
python eval/consensus.py \
  --preds predictions/sbart.jsonl predictions/sick.jsonl predictions/instructds.jsonl \
  --metric rouge1 \
  --out predictions/consensus.jsonl
```

### 6. Chạy demo Gradio

```bash
python demo/app.py
# Hoặc bật suy luận trực tiếp BART-large (và InstructDS trên GPU):
python demo/app.py --bart_model runs/bart_large/best --share
```