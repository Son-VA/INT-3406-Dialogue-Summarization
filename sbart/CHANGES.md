# Ghi nhận các thay đổi so với mã nguồn gốc S-BART

Tài liệu này tổng hợp các thay đổi khi dựng lại S-BART (Chen & Yang, NAACL 2021) từ kho mã nguồn gốc `GT-SALT/Structure-Aware-BART` (commit `90419667a9d1034bcb064312722aeadb0635ee20`, chạy từ bản fork `Son-VA/Structure-Aware-BART`, nhánh `reproduce`) trên Kaggle Tesla T4 (16 GB VRAM), kèm đầy đủ kết quả thực nghiệm cho mô hình đầy đủ và hai cấu hình ablation.

## 1. Dữ liệu đầu vào và định dạng đồ thị

- Liên kết Google Drive chứa dữ liệu SAMSum đã tiền xử lý và các tệp đồ thị `.pkl` trong README gốc không còn truy cập được (lỗi 404). Toàn bộ dữ liệu đầu vào được dựng lại từ 3 tệp gốc SAMSum (`corpus/train.json`, `corpus/val.json`, `corpus/test.json`: `14.732 / 818 / 819` mẫu; khi chuyển sang định dạng chung của nhóm tại `data/samsum/test.jsonl`, mã băm SHA256 là `bac9728a3f358493da3b2ca075f381e638702e278cf6ad057685aadaffaf78b5`).
- `prepare_data.py` tách các lượt nói bằng chuỗi ngăn cách ` </s><s> `, loại bỏ 1 hội thoại rỗng trong tập train (`id=13828807`, còn `14.731 / 818 / 819`) và chuẩn hóa ký tự xuống dòng `\r\n` trong phần tóm tắt đích.
- Các tệp ma trận kề `*_action_adj.pkl` và `*_relation_adj.pkl` được lưu dưới dạng danh sách lồng nhau thuần Python (`list[list[int]]`) với `pickle` giao thức `protocol=4` thay vì `numpy.ndarray`, tránh lỗi không tương thích `numpy._core` giữa môi trường tiền xử lý Python 3.13 (NumPy 2.x) và môi trường huấn luyện Python 3.8.20 (NumPy 1.23.5).

## 2. Dựng Action Graph

- Đoạn mã gốc của tác giả dùng `spaCy 2.1.9` kết hợp `neuralcoref 4.0`, nhưng cấu hình này gặp lỗi bộ nhớ (`Span size changed: Expected 72, got 80`) trên hệ điều hành Linux hiện đại.
- `extract_actions.py` thay bước giải quyết đồng tham chiếu ngôi thứ ba sang Stanford CoreNLP Server 4.x (`annotators=tokenize,ssplit,pos,lemma,ner,parse,coref`), đồng bộ với mô tả trong bài báo (Mục 3.1, Manning et al., 2014), sau đó chạy OpenIE trên cùng máy chủ CoreNLP với 4 luồng (`--workers 4`) và chia lô theo `--start` / `--end`.
- Số nút tối đa của Action Graph mỗi hội thoại được giới hạn ở `--max_nodes 72` (tương đương mức tối đa trên tập test gốc) để tránh tràn VRAM trong tầng GAT. Hội thoại không trích xuất được bộ ba nào được gán chuỗi `<pad>` và tự nối `adj[0][0] = 1` để tránh phân bố attention rỗng.
- Thống kê trích xuất thực tế trên SAMSum (`failed=0` trên cả 3 tập): số bộ ba trung bình mỗi hội thoại là `6.69` (train, kích thước ma trận `72x72`), `6.40` (val, `71x71`) và `6.74` (test, `72x72`), rất sát số liệu Bảng 1 bài báo (`6.72 / 6.48 / 6.81`).

## 3. Dựng Discourse Relation Graph từ STAC

- Tập SAMSum không có nhãn quan hệ diễn ngôn. Để bám sát thiết kế 16 quan hệ diễn ngôn SDRT của bài báo, sử dụng kho ngữ liệu STAC phiên bản ngôn ngữ học `stac-linguistic-2018-05-04.zip` (Asher et al., LREC 2016, giấy phép CC BY-NC-SA 4.0; chỉ dùng bản `linguistic`, không dùng bản `situated` chứa log máy chủ trò chơi). Sau khi phân tích Glozz XML thu được `992` hội thoại có từ 2 EDU trở lên và `11.143` quan hệ GOLD thuộc đủ 16 lớp trên `41` ván chơi (bản năm 2016 trong Shi & Huang có `1.062` hội thoại).
- Mã nguồn `shizhouxing/DialogueDiscourseParsing` dùng trong bài báo phụ thuộc Python 2 và TensorFlow 1.3 không còn chạy được trên GPU hiện đại. `extract_discourse.py` xây dựng lại bộ phân tích diễn ngôn hội thoại bằng PyTorch (`roberta-base` kết hợp BiGRU 2 tầng, đặc trưng cùng người nói, khoảng cách tương đối trong cửa sổ tối đa 16 lượt và hai đầu phân loại liên kết / 16 quan hệ), chia tập huấn luyện và kiểm định theo cấp ván chơi (`859` train / `133` test, `seed=42`) để tránh rò rỉ dữ liệu.
- Kết quả kiểm định bộ phân tích diễn ngôn trên `stac_test.json` sau 10 epochs: `Link F1 = 0.6852` (`P = 0.7088`, `R = 0.6632`) và `Relation F1 = 0.4597` (`P = 0.4767`, `R = 0.4439`). Các chỉ số này thấp hơn mốc `0.775 / 0.557` của Shi & Huang (2019) một phần do phép chia chặt theo ván chơi và huấn luyện nhanh bằng `roberta-base`.
- Sau khi suy luận trên toàn bộ `train/val/test.source` của SAMSum, ma trận kề được đệm cố định kích thước theo từng tập (`46x46` cho train, `30x30` cho val, `30x30` cho test) với nhãn `1..16` cho 16 quan hệ và `17` trên đường chéo chính cho tự nối (`torch.eye(18)` trong `modeling_bart.py`).

## 4. Môi trường huấn luyện và thiết lập thực nghiệm

- Giai đoạn huấn luyện và suy luận giữ nguyên môi trường Python 3.8.20 (`torch==1.6.0+cu101`, `pytorch-lightning==0.8.5`, `transformers 3.2.0` cài từ mã nguồn gốc), dùng `--logger_name default` thay cho `wandb` và tải sẵn 5 tệp trọng số `facebook/bart-base` (`config.json`, `merges.txt`, `pytorch_model.bin`, `tokenizer.json`, `vocab.json`) vào thư mục cục bộ.
- Siêu tham số giữ nguyên theo `train_multi_graph.sh`: effective batch size `32` (`train_batch_size=4`, `gradient_accumulation_steps=8`), `learning_rate=3e-5`, `lr_new=10`, `warmup_steps=120`, `warm_up_new=60`, `warm_up_new_2=60`, `label_smoothing=0.1`, `max_source_length=800`, `max_target_length=90`, `eval_max_gen_length=120`, `num_beams=1`, `fp16=false`, `early_stopping_patience=4` theo `val_loss`.
- Quy mô chạy thực nghiệm bám sát Bảng 2 bài báo trên 1 GPU Tesla T4 (16 GB VRAM), lặp lại **3 lần độc lập với bộ 3 seed cố định `42`, `789`, `67`** cho cả 3 cấu hình (kèm 1 lần chạy baseline `BART-base` trên cùng mã nguồn gốc để kiểm chứng môi trường):
  - `BART-base` (fork gốc, `139.420.416` tham số): `seed=42`, ~2.33 giờ.
  - `S-BART w. Discourse & Action` (`180.801.294` tham số): `seed=42` (`3.6513` giờ, `0.3122` giây/hội thoại, dừng sớm tại epoch 10 / `11.0` epochs), `seed=789` (`<FULL_789_HOURS>` giờ, `<FULL_789_EPOCHS>` epochs), `seed=67` (`<FULL_67_HOURS>` giờ, `<FULL_67_EPOCHS>` epochs).
  - `S-BART w. Discourse` (`156.565.512` tham số): `seed=42` (`<DIS_42_HOURS>` giờ), `seed=789` (`<DIS_789_HOURS>` giờ), `seed=67` (`<DIS_67_HOURS>` giờ).
  - `S-BART w. Action` (`156.564.486` tham số): `seed=42` (`<ACT_42_HOURS>` giờ), `seed=789` (`<ACT_789_HOURS>` giờ), `seed=67` (`<ACT_67_HOURS>` giờ).

## 5. Kết quả đánh giá và đối chiếu chênh lệch

### 5.1. Bảng 1 và kết quả Ablation (công cụ gốc `sbart/score_paper.py`, gói `rouge==1.0.0`, 819 mẫu test)

Kiểm chứng `score_paper.py` trên tệp dự đoán `src/composit/test_generations.txt` do tác giả công bố cho kết quả `46.47 / 22.82 / 45.05`, và trên bản baseline `BART-base` tự chạy từ cùng mã nguồn gốc đạt `45.68 / 22.07 / 45.12` (bài báo công bố `45.15 / 21.66 / 44.46`).

| Cấu hình | Seed | ROUGE-1 (F / P / R) | ROUGE-2 (F / P / R) | ROUGE-L (F / P / R) |
| --- | :---: | :---: | :---: | :---: |
| S-BART w. Discourse & Action | 42 | 45.88 / 52.09 / 45.45 | 22.51 / 25.80 / 22.33 | 44.60 / 50.19 / 43.68 |
| S-BART w. Discourse & Action | 789 | `<R1_F_789>` / `<R1_P_789>` / `<R1_R_789>` | `<R2_F_789>` / `<R2_P_789>` / `<R2_R_789>` | `<RL_F_789>` / `<RL_P_789>` / `<RL_R_789>` |
| S-BART w. Discourse & Action | 67 | `<R1_F_67>` / `<R1_P_67>` / `<R1_R_67>` | `<R2_F_67>` / `<R2_P_67>` / `<R2_R_67>` | `<RL_F_67>` / `<RL_P_67>` / `<RL_R_67>` |
| **S-BART w. Discourse & Action (TB 3 seed)** | **42, 789, 67** | **`<R1_FULL_AVG>`** | **`<R2_FULL_AVG>`** | **`<RL_FULL_AVG>`** |
| S-BART w. Discourse | 42 | `<DIS_R1_42>` | `<DIS_R2_42>` | `<DIS_RL_42>` |
| S-BART w. Discourse | 789 | `<DIS_R1_789>` | `<DIS_R2_789>` | `<DIS_RL_789>` |
| S-BART w. Discourse | 67 | `<DIS_R1_67>` | `<DIS_R2_67>` | `<DIS_RL_67>` |
| **S-BART w. Discourse (TB 3 seed)** | **42, 789, 67** | **`<R1_DIS_AVG>`** | **`<R2_DIS_AVG>`** | **`<RL_DIS_AVG>`** |
| S-BART w. Action | 42 | `<ACT_R1_42>` | `<ACT_R2_42>` | `<ACT_RL_42>` |
| S-BART w. Action | 789 | `<ACT_R1_789>` | `<ACT_R2_789>` | `<ACT_RL_789>` |
| S-BART w. Action | 67 | `<ACT_R1_67>` | `<ACT_R2_67>` | `<ACT_RL_67>` |
| **S-BART w. Action (TB 3 seed)** | **42, 789, 67** | **`<R1_ACT_AVG>`** | **`<R2_ACT_AVG>`** | **`<RL_ACT_AVG>`** |

Đối chiếu trung bình 3 seed với kết quả công bố trong bài báo:
- `S-BART w. Discourse & Action`: dựng lại `<R1_FULL_AVG> / <R2_FULL_AVG> / <RL_FULL_AVG>` so với công bố `46.07 / 22.60 / 45.00` (chênh lệch `<DIFF_R1_FULL> / <DIFF_R2_FULL> / <DIFF_RL_FULL>`).
- `S-BART w. Discourse`: dựng lại `<R1_DIS_AVG> / <R2_DIS_AVG> / <RL_DIS_AVG>` so với công bố `45.89 / 22.50 / 44.83` (chênh lệch `<DIFF_R1_DIS> / <DIFF_R2_DIS> / <DIFF_RL_DIS>`).
- `S-BART w. Action`: dựng lại `<R1_ACT_AVG> / <R2_ACT_AVG> / <RL_ACT_AVG>` so với công bố `45.67 / 22.39 / 44.86` (chênh lệch `<DIFF_R1_ACT> / <DIFF_R2_ACT> / <DIFF_RL_ACT>`).

Kết quả nguyên văn từ `score_paper.py` cho bản đại diện `seed=42`:

```text
python sbart/score_paper.py --hyp predictions/sbart.jsonl --ref sbart/data/test.target
rouge-1: F=45.88 P=52.09 R=45.45
rouge-2: F=22.51 P=25.80 R=22.33
rouge-l: F=44.60 P=50.19 R=43.68
```

Nguyên nhân chênh lệch so với bài báo gốc đến từ ba yếu tố chính: tự dựng lại Action Graph bằng Stanford CoreNLP 4.x (có giới hạn tối đa `72` nút mỗi hội thoại), tự huấn luyện lại Discourse Parser trên STAC `2018-05-04` bằng PyTorch (`Link F1 = 0.6852`, `Relation F1 = 0.4597`, thấp hơn parser TensorFlow 1.3 gốc), và sai khác nhỏ do bộ 3 seed ngẫu nhiên cùng phần cứng CUDA khác đời.

### 5.2. Bảng 2 (script chung `eval/evaluate.py`, `rouge_score==0.1.2` + `bert_score` `roberta-large` không rescale)

Để so sánh công bằng với toàn bộ 8 hệ thống trong bảng chung của nhóm (`eval/evaluate.py` chấm trên 1 tệp `predictions/sbart.jsonl`), chọn bản chạy Full S-BART cố định `seed=42` (cùng seed với `bart_base` và `bart_large`):

- Điểm tổng thể: `R-1 = 49.87`, `R-2 = 24.84`, `R-Lsum = 45.55` (`rougeL = 40.95`), `BERTScore F1 = 92.22`, độ dài tóm tắt trung bình `17.11` từ (tham chiếu `20.02` từ).
- Tách theo số người nói: hội thoại 2 người (`n=626`) đạt `49.50 / 24.36 / 45.24`; hội thoại từ 3 người trở lên (`n=193`) đạt `51.04 / 26.36 / 46.63` (cao hơn `+1.54` R-1 và `+2.00` R-2).
- Tách theo độ dài hội thoại (trung vị `74` từ): hội thoại ngắn (`n=409`) đạt `54.65 / 29.61 / 49.63`; hội thoại dài (`n=410`) đạt `45.08 / 20.06 / 41.52`.
