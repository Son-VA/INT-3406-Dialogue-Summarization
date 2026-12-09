# CHANGES: đối chiếu `sick/` với mã gốc của tác giả

- Mã gốc: <https://github.com/SeungoneKim/SICK_Summarization>.
- Paper: Kim et al., *Mind the Gap! Injecting Commonsense Knowledge for Abstractive Dialogue Summarization*, COLING 2022.

Mã gốc yêu cầu Python 3.8, PyTorch 1.10 và `transformers` 4.13 nên không chạy được trên môi trường PyTorch/CUDA hiện tại. Thư mục `sick/` không copy nguyên văn mã gốc mà viết lại (port) sang `transformers` 4.46.3, giữ nguyên logic dựng đầu vào và hàm loss của tác giả.

## Phân loại file

| File | Nguồn | Tương ứng trong mã gốc |
|---|---|---|
| `sick_lib/data.py` | Port | `data/dataset.py` (`SamsumDataset.__getitem__`, `process_media_msg`) |
| `sick_lib/modeling.py` | Port | `models/bart.py` (`BartForConditionalGeneration_DualDecoder`), cơ chế khởi tạo tương ứng `utils/util.py` (`load_checkpoint`) |
| `sick_lib/metrics.py` | Port | `utils/rouge.py` và phần chấm ROUGE/BERTScore trong `src/inference.py` |
| `train.py` | Port | `src/train_summarization_context.py` (SICK), `src/train_summarization_full.py` (SICK++), `src/trainer.py` (`DualDecoderTrainer`) |
| `evaluate_test.py` | Port | `src/inference.py` |
| `sick_lib/common.py` | Tự viết | Tiện ích seed, JSON, SHA-256, tách câu, thông tin môi trường |
| `generate_commonsense.py` | Tự viết | Sinh `COMET_data` bằng COMET-ATOMIC 2020 + SBERT thay cho file tác giả (link 404) |
| `build_inputs.py` | Tự viết | Gọi `sick_lib/data.py` dựng file `train/validation/test.jsonl` và thống kê độ dài |
| `run_pipeline.py` | Tự viết | Chạy tuần tự toàn bộ quy trình trên máy cục bộ |
| `results/*`, `docs/*`, `README.md`, `CHANGES.md` | Tự viết | Kết quả thực nghiệm, hướng dẫn gán nhãn và báo cáo |