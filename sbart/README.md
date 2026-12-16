# Dựng lại mô hình S-BART trên SAMSum

Link bài báo Structure-Aware BART (Chen & Yang, NAACL 2021): `https://aclanthology.org/2021.naacl-main.109/`
Link mã nguồn cho bài báo: `https://github.com/SALT-NLP/Structure-Aware-BART`, được fork về `https://github.com/Son-VA/Structure-Aware-BART.git`, sử dụng nhánh `reproduce`
Thư mục `sbart/` chứa mã nguồn tiền xử lý dữ liệu, dựng và sử dụng hai đồ thị cấu trúc (Action Graph và Discourse Relation Graph), chuẩn hóa file dự đoán và chấm điểm tuân theo bài báo.

## Cấu trúc file trong `sbart/`

- `prepare_data.py`: chuyển 3 file `train.json`, `val.json`, `test.json` trong `corpus/` sang định dạng `.source` và `.target` (`14.731 / 818 / 819` hội thoại).
- `extract_actions.py`: gọi Stanford CoreNLP Server 4.x (Coref và OpenIE) để trích xuất bộ ba hành động và dựng `*_actions.pkl`, `*_action_adj.pkl`.
- `extract_discourse.py`: phân tích kho ngữ liệu STAC bản linguistic (Glozz XML), huấn luyện bộ phân tích diễn ngôn bằng PyTorch và dự đoán `*_relation_adj.pkl` cho SAMSum.
- `to_predictions.py`: chuyển `test_generations.txt` (819 dòng) sang `predictions/sbart.jsonl` và `predictions/sbart.meta.json` đúng chuẩn nhóm.
- `score_paper.py`: chấm ROUGE-1, ROUGE-2, ROUGE-L bằng gói `rouge==1.0.0` (đúng công cụ `pltrdy/rouge` của bài báo).
- `requirements.txt`: danh sách thư viện cố định cho môi trường huấn luyện Python 3.8.20 trên Kaggle.
- `CHANGES.md`: nhật ký toàn bộ thay đổi so với thiết lập gốc và bảng kết quả thực nghiệm chi tiết.

## Quy trình dựng lại trên Kaggle

### Bước 0. Chuẩn bị dữ liệu local và 3 Kaggle Datasets

Dữ liệu đầu vào ban đầu gồm:

- Bộ dữ liệu SAMSum gốc giải nén từ `corpus.7z` gồm `train.json`, `val.json`, `test.json` (với `14.732 / 818 / 819` mẫu)
- Bộ dữ liệu STAC phiên bản linguistic `stac-linguistic-2018-05-04.zip` tải từ IRIT (Asher et al., LREC 2016; không dùng bản `situated`): `https://www.irit.fr/STAC/stac-linguistic-2018-05-04.zip`

Chạy `prepare_data.py` để tạo các file văn bản tách lượt bằng ` </s><s> ` (tự động loại 1 hội thoại rỗng `id=13828807` trong tập train, còn `14.731 / 818 / 819`):

```bash
python sbart/prepare_data.py --in_dir corpus --out_dir sbart/data
```

Tạo 3 Kaggle Datasets để sử dụng vào các phiên chạy Kaggle:

1. `sbart-samsum`: gồm 6 file trong `sbart/data/` (`train/val/test.source`, `train/val/test.target`) và 3 file gốc `train/val/test.json`.
2. `sbart-scripts`: gồm 6 file `prepare_data.py`, `extract_actions.py`, `extract_discourse.py`, `to_predictions.py`, `score_paper.py`, `requirements.txt`.
3. `stac-linguistic`: file `stac-linguistic-2018-05-04.zip`.

---

### Bước 1. Dựng Action Graph (Kaggle CPU, bật Internet)

Mở một phiên Kaggle dùng **CPU (4 cores, 30 GB RAM)**, bật **Internet On**, gắn 2 Dataset `sbart-samsum` và `sbart-scripts`. Tải Stanford CoreNLP từ kho `stanfordnlp/CoreNLP` trên Hugging Face và chạy `extract_actions.py`:

```bash
set -e

SCRIPTS_DIR=$(dirname "$(find ../input -name extract_actions.py | head -n 1)")
DATA_DIR=$(dirname "$(find ../input -name test.json | head -n 1)")

curl -fL --retry 3 \
  https://huggingface.co/stanfordnlp/CoreNLP/resolve/main/stanford-corenlp-latest.zip \
  -o corenlp.zip
unzip -q corenlp.zip
mv stanford-corenlp-4.* corenlp
rm -f corenlp.zip

python "$SCRIPTS_DIR/extract_actions.py" triples \
  --split test --in_dir "$DATA_DIR" --out_dir graph \
  --corenlp_dir corenlp --memory 6g --workers 4

python "$SCRIPTS_DIR/extract_actions.py" triples \
  --split val --in_dir "$DATA_DIR" --out_dir graph \
  --corenlp_dir corenlp --memory 6g --workers 4

python "$SCRIPTS_DIR/extract_actions.py" triples \
  --split train --in_dir "$DATA_DIR" --out_dir graph \
  --corenlp_dir corenlp --memory 6g --workers 4 --start 0 --end 7500

python "$SCRIPTS_DIR/extract_actions.py" triples \
  --split train --in_dir "$DATA_DIR" --out_dir graph \
  --corenlp_dir corenlp --memory 6g --workers 4 --start 7500

for sp in test val train; do
  python "$SCRIPTS_DIR/extract_actions.py" graphs \
    --split "$sp" --out_dir graph --max_nodes 72
done

mkdir -p out_graphs
cp graph/*_actions.pkl graph/*_action_adj.pkl out_graphs/
```

Lưu 6 file trong `out_graphs/` (`train/val/test_actions.pkl` và `train/val/test_action_adj.pkl`), download hoặc tạo thành Kaggle Dataset mới tên `sbart-graphs`.

---

### Bước 2. Dựng Discourse Relation Graph từ STAC (Kaggle GPU T4, bật Internet)

Mở một phiên Kaggle dùng **GPU T4**, bật **Internet On**, giữ nguyên môi trường Python và PyTorch mặc định của Kaggle, gắn 3 Dataset `stac-linguistic`, `sbart-samsum` và `sbart-scripts`:

```bash
set -e

SCRIPTS_DIR=$(dirname "$(find ../input -name extract_discourse.py | head -n 1)")
DATA_DIR=$(dirname "$(find ../input -name train.source | head -n 1)")
STAC_PATH=$(find ../input -name "stac-linguistic*.zip" | head -n 1)
if [ -z "$STAC_PATH" ]; then
  STAC_PATH=$(dirname "$(find ../input -type d -name "pilot_spect" | head -n 1)")
fi

python "$SCRIPTS_DIR/extract_discourse.py" convert-stac \
  --stac_path "$STAC_PATH" \
  --out_dir stac_json --val_ratio 0.1 --seed 42

python "$SCRIPTS_DIR/extract_discourse.py" train-parser \
  --train_json stac_json/stac_train.json \
  --val_json stac_json/stac_test.json \
  --out_dir parser_ckpt \
  --backbone roberta-base \
  --epochs 10 --lr 3e-5 --head_lr 5e-4 --hidden_dim 512 --max_dist 16 --seed 42

python "$SCRIPTS_DIR/extract_discourse.py" predict-samsum \
  --ckpt parser_ckpt/parser.pt \
  --data_dir "$DATA_DIR" \
  --out_dir out_rel_graphs \
  --splits train val test
```

Bổ sung 3 file `train/val/test_relation_adj.pkl` trong `out_rel_graphs/`, gom cùng với 6 file từ Bước 1 vào cùng Kaggle Dataset `sbart-graphs` (tổng cộng 9 file `.pkl`).

---

### Bước 3. Dựng môi trường Python 3.8.20 và gom dữ liệu huấn luyện (Kaggle GPU T4)

Mở phiên Kaggle dùng **GPU T4**, bật **Internet On**, gắn 3 Dataset `sbart-samsum`, `sbart-graphs` và `sbart-scripts`. Cài Miniforge, môi trường Python 3.8.20 theo `requirements.txt`, clone nhánh `reproduce` của fork mô hình gốc và tải cục bộ 5 file trọng số `facebook/bart-base`:

```bash
set -e

SCRIPTS_DIR=$(dirname "$(find ../input -name requirements.txt | head -n 1)")
DATA_INPUT=$(dirname "$(find ../input -name train.source | head -n 1)")
GRAPH_INPUT=$(dirname "$(find ../input -name train_action_adj.pkl | head -n 1)")

git clone --branch reproduce --depth 1 https://github.com/Son-VA/Structure-Aware-BART.git sbart_src

wget -q -O Miniforge3.sh https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
bash Miniforge3.sh -b -p ./miniforge
./miniforge/bin/conda create -y -n sbart python=3.8
SBART_PY="$(pwd)/miniforge/envs/sbart/bin/python"

"$SBART_PY" -m pip install -r "$SCRIPTS_DIR/requirements.txt"
"$SBART_PY" -m pip install --no-deps -e sbart_src/transformers

mkdir -p bart-base
for fname in config.json merges.txt pytorch_model.bin tokenizer.json vocab.json; do
  wget -q -O "bart-base/$fname" "https://huggingface.co/facebook/bart-base/resolve/main/$fname"
done

mkdir -p data
cp "$DATA_INPUT"/*.source "$DATA_INPUT"/*.target data/
cp "$GRAPH_INPUT"/*.pkl data/
```

---

### Bước 4. Huấn luyện S-BART và 2 cấu hình Ablation (3 seed: `42`, `789`, `67`)

Chạy từ thư mục `sbart_src/src` bằng `$SBART_PY`. Với mỗi cấu hình bên dưới, lặp lại 3 lần bằng cách thay `SEED` lần lượt là `42`, `789`, `67` và đổi `OUT_DIR` tương ứng để không ghi đè kết quả.

Đặt biến đường dẫn chung trước khi chạy:

```bash
WORK_ROOT="$(pwd)"
SBART_PY="$WORK_ROOT/miniforge/envs/sbart/bin/python"
SEED=42
```

#### 4.1. S-BART đầy đủ (`Discourse & Action`, kết hợp song song `--composit`)

```bash
cd "$WORK_ROOT/sbart_src/src"
"$SBART_PY" train.py \
  --data_dir "$WORK_ROOT/data" \
  --model_name_or_path "$WORK_ROOT/bart-base" \
  --config_name bart_config_10_7.json \
  --cache_dir "$WORK_ROOT/cache" \
  --output_dir "$WORK_ROOT/run_sbart_s${SEED}" \
  --task summarization --gpus 1 --do_train --do_predict \
  --learning_rate 3e-5 --lr_scheduler polynomial --weight_decay 0.01 \
  --warmup_steps 120 --num_train_epochs 20 --check_val_every_n_epoch 1 \
  --early_stopping_patience 4 --val_metric loss --label_smoothing 0.1 \
  --max_source_length 800 --max_target_length 90 --eval_max_gen_length 120 \
  --max_grad_norm 0.1 --dropout 0.1 --attention_dropout 0.1 \
  --train_batch_size 4 --eval_batch_size 2 --gradient_accumulation_steps 8 \
  --sortish_sampler --seed "$SEED" --num_workers 1 --logger_name default \
  --lr_new 10 --warm_up_new 60 --warm_up_new_2 60 \
  --discourse_graph --relation --discourse_attn_head 2 \
  --action_graph --action_encoder_attn_head 2 --composit
```

#### 4.2. Ablation 1: S-BART chỉ dùng Discourse Graph (`S-BART w. Discourse`)

```bash
cd "$WORK_ROOT/sbart_src/src"
"$SBART_PY" train.py \
  --data_dir "$WORK_ROOT/data" \
  --model_name_or_path "$WORK_ROOT/bart-base" \
  --config_name bart_config_10_7.json \
  --cache_dir "$WORK_ROOT/cache" \
  --output_dir "$WORK_ROOT/run_sbart_discourse_s${SEED}" \
  --task summarization --gpus 1 --do_train --do_predict \
  --learning_rate 3e-5 --lr_scheduler polynomial --weight_decay 0.01 \
  --warmup_steps 120 --num_train_epochs 20 --check_val_every_n_epoch 1 \
  --early_stopping_patience 4 --val_metric loss --label_smoothing 0.1 \
  --max_source_length 800 --max_target_length 90 --eval_max_gen_length 120 \
  --max_grad_norm 0.1 --dropout 0.1 --attention_dropout 0.1 \
  --train_batch_size 4 --eval_batch_size 2 --gradient_accumulation_steps 8 \
  --sortish_sampler --seed "$SEED" --num_workers 1 --logger_name default \
  --lr_new 10 --warm_up_new 60 --warm_up_new_2 60 \
  --discourse_graph --relation --discourse_attn_head 2
```

#### 4.3. Ablation 2: S-BART chỉ dùng Action Graph (`S-BART w. Action`)

```bash
cd "$WORK_ROOT/sbart_src/src"
"$SBART_PY" train.py \
  --data_dir "$WORK_ROOT/data" \
  --model_name_or_path "$WORK_ROOT/bart-base" \
  --config_name bart_config_10_7.json \
  --cache_dir "$WORK_ROOT/cache" \
  --output_dir "$WORK_ROOT/run_sbart_action_s${SEED}" \
  --task summarization --gpus 1 --do_train --do_predict \
  --learning_rate 3e-5 --lr_scheduler polynomial --weight_decay 0.01 \
  --warmup_steps 120 --num_train_epochs 20 --check_val_every_n_epoch 1 \
  --early_stopping_patience 4 --val_metric loss --label_smoothing 0.1 \
  --max_source_length 800 --max_target_length 90 --eval_max_gen_length 120 \
  --max_grad_norm 0.1 --dropout 0.1 --attention_dropout 0.1 \
  --train_batch_size 4 --eval_batch_size 2 --gradient_accumulation_steps 8 \
  --sortish_sampler --seed "$SEED" --num_workers 1 --logger_name default \
  --lr_new 10 --warm_up_new 60 --warm_up_new_2 60 \
  --discourse_attn_head 2 --action_graph --action_encoder_attn_head 2
```

---

### Bước 5. Chấm điểm Bảng 1, xuất dự đoán chuẩn nhóm và chấm Bảng 2

Chấm Bảng 1 theo công cụ gốc `rouge==1.0.0` cho từng file `test_generations.txt` (chạy trong môi trường Python 3.8):

```bash
"$SBART_PY" "$SCRIPTS_DIR/score_paper.py" \
  --hyp "$WORK_ROOT/run_sbart_s${SEED}/test_generations.txt" \
  --ref "$WORK_ROOT/data/test.target" \
  --out_json "$WORK_ROOT/run_sbart_s${SEED}/paper_rouge.json"
```

Chuyển đổi file `test_generations.txt` của bản nộp chính (Full S-BART `seed=42`) sang định dạng chuẩn nhóm tại thư mục gốc repo (với `data/samsum/test.jsonl` có SHA256 `bac9728a3f358493da3b2ca075f381e638702e278cf6ad057685aadaffaf78b5`) và chấm Bảng 2:

```bash
python sbart/to_predictions.py \
  --gen_txt test_generations.txt \
  --test_file data/samsum/test.jsonl \
  --out_jsonl predictions/sbart.jsonl \
  --model sbart \
  --params 180801294 \
  --gpu "Tesla T4" \
  --train_hours 3.6513 \
  --infer_sec_per_dialogue 0.3122 \
  --batch_size 32 \
  --seed 42 \
  --epochs 11.0 \
  --num_beams 1

python eval/evaluate.py --test data/samsum/test.jsonl --pred predictions/sbart.jsonl
```

## Tóm tắt kết quả dựng lại (SAMSum test, 819 hội thoại)

### Bảng 1 (công cụ gốc `rouge==1.0.0`, trung bình 3 seed `42, 789, 67`)

| Mô hình | Bài báo (R-1 / R-2 / R-L) | Dựng lại (R-1 / R-2 / R-L) |
| --- | :---: | :---: |
| BART-base (fork gốc, seed 42) | 45.15 / 21.66 / 44.46 | 45.68 / 22.07 / 45.12 |
| S-BART w. Discourse (TB 3 seed) | 45.89 / 22.50 / 44.83 | `<R1_DIS_AVG>` / `<R2_DIS_AVG>` / `<RL_DIS_AVG>` |
| S-BART w. Action (TB 3 seed) | 45.67 / 22.39 / 44.86 | `<R1_ACT_AVG>` / `<R2_ACT_AVG>` / `<RL_ACT_AVG>` |
| S-BART w. Discourse & Action (TB 3 seed) | 46.07 / 22.60 / 45.00 | `<R1_FULL_AVG>` / `<R2_FULL_AVG>` / `<RL_FULL_AVG>` |

### Bảng 2 (script chung `eval/evaluate.py`, bản nộp `predictions/sbart.jsonl` seed 42)

| Mô hình | R-1 | R-2 | R-Lsum | BERTScore F1 | Độ dài TB |
| --- | ---: | ---: | ---: | ---: | ---: |
| S-BART | 49.87 | 24.84 | 45.55 | 92.22 | 17.11 |
