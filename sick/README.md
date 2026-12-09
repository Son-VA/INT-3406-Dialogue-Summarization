# SICK / SICK++ trên SAMSum

Bản tái hiện *Mind the Gap! Injecting Commonsense Knowledge for Abstractive Dialogue Summarization* (Kim et al., COLING 2022) với backbone `facebook/bart-large-xsum`.

- Mã gốc: <https://github.com/SeungoneKim/SICK_Summarization>.
- Port sang `transformers` 4.46.3.
- Báo cáo phần SICK / SICK++: [`docs/BAO_CAO_SICK.md`](docs/BAO_CAO_SICK.md).
- Hướng dẫn gán nhãn phân tích lỗi: [`docs/HUONG_DAN_GAN_NHAN.md`](docs/HUONG_DAN_GAN_NHAN.md).

## Dữ liệu và tri thức thường thức

- **SAMSum:** dùng bản gốc từ `corpus.7z` trên arXiv (14.732 train / 818 validation / 819 test). Không dùng mirror `knkarthick/samsum` vì thiếu mẫu train rỗng `id=13828807` (vị trí 6054 trong bản gốc).
- **Commonsense:** link Google Drive chứa `COMET_data` của tác giả và checkpoint PARA-COMET đều trả về 404. Nhóm tự sinh bằng COMET-ATOMIC 2020 BART + SBERT và đối chiếu với các dòng **w/ COMET** trong Table 4 của paper.

## Kết quả đã ghi nhận (SAMSum test, 819 mẫu)

Kết quả đầy đủ lưu tại `results/`:

| Mô hình | R-1 | R-2 | R-Lsum | BERTScore (`bert-base-uncased`) | BERTScore (`roberta-large`) |
|---|---:|---:|---:|---:|---:|
| SICK w/ COMET (paper) | 53.04 | 27.60 | 48.49 | 71.61 | - |
| SICK (nhóm) | 52.73 | 27.64 | 48.55 | 71.39 | 92.01 |
| SICK++ w/ COMET (paper) | 53.24 | 28.10 | 48.90 | 71.71 | - |
| SICK++ (nhóm) | 52.59 | 27.56 | 48.46 | 71.37 | 92.00 |

## Cấu trúc thư mục

| Đường dẫn | Vai trò |
|---|---|
| `sick_lib/` | Thư viện dùng chung: dựng input (`data.py`), kiến trúc dual decoder (`modeling.py`), ROUGE/BERTScore (`metrics.py`), tiện ích (`common.py`) |
| `generate_commonsense.py` | Sinh 5 quan hệ COMET-ATOMIC 2020 (beam 5) và chọn ứng viên gần nhất bằng SBERT ra `data/COMET_data/` |
| `build_inputs.py` | Chèn tri thức `<I> ... </I>` thành `input_text` (SICK) và `target_cs` (SICK++) |
| `train.py` | Fine-tune `--mode sick`, `sickpp` hoặc `base` (không commonsense) |
| `evaluate_test.py` | Suy luận tập test (beam 20), chấm ROUGE-1/2/L/Lsum và BERTScore theo script paper |
| `run_pipeline.py` | Chạy tuần tự toàn bộ quy trình |
| `results/` | Kết quả đánh giá script paper và nhật ký chạy đã ghi nhận |
| `docs/` | Báo cáo SICK/SICK++ và hướng dẫn gán nhãn lỗi |

### Chạy toàn bộ quy trình

```bash
cd sick
pip install -r requirements.txt

# Chạy lần lượt: commonsense -> build_inputs -> train_sick -> train_sickpp -> eval -> export
python run_pipeline.py
```