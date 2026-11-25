import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    set_seed,
)
from transformers.trainer_utils import get_last_checkpoint

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from eval.io_utils import SAMSUM_DIR, read_jsonl, sha256_file, write_jsonl


def clean_ref(value):
    s = str(value)
    p = Path(s)
    if p.exists() or p.is_absolute() or s.startswith(("/", "\\")):
        try:
            return p.resolve().relative_to(REPO_ROOT).as_posix()
        except ValueError:
            return p.name
    return s


def saved_ckpt_ref(best_dir, runs_dir, out_name):
    try:
        return best_dir.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        runs_label = runs_dir.name or "runs"
        return f"{runs_label}/{out_name}/best"


class SamSumDataset(Dataset):
    def __init__(self, rows, tokenizer, max_input_len, max_target_len):
        enc = tokenizer([r["dialogue"].strip() for r in rows], max_length=max_input_len, truncation=True)
        lab = tokenizer(text_target=[r["summary"].strip() for r in rows], max_length=max_target_len, truncation=True)
        self.items = [
            {
                "input_ids": enc["input_ids"][i],
                "attention_mask": enc["attention_mask"][i],
                "labels": lab["input_ids"][i],
            }
            for i in range(len(rows))
        ]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


def generate_test(model, tokenizer, rows, device, max_in, max_out, beams, batch_size, fp16):
    # Gradient checkpointing turns off KV cache during training; re-enable it for decoding.
    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    model.eval()
    model.to(device)
    if fp16 and device == "cuda":
        model.half()

    preds = []
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            batch = rows[start : start + batch_size]
            enc = tokenizer(
                [r["dialogue"].strip() for r in batch],
                max_length=max_in,
                truncation=True,
                padding=True,
                return_tensors="pt",
            ).to(device)
            out_ids = model.generate(**enc, num_beams=beams, max_new_tokens=max_out)
            texts = tokenizer.batch_decode(out_ids, skip_special_tokens=True)
            for row, text in zip(batch, texts):
                preds.append({"id": str(row["id"]), "summary": text.strip()})

    if device == "cuda":
        torch.cuda.synchronize()
    return preds, (time.perf_counter() - t0) / len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", required=True)
    ap.add_argument("--out_name", required=True)
    ap.add_argument("--samsum_dir", type=Path, default=SAMSUM_DIR)
    ap.add_argument("--runs_dir", type=Path, default=REPO_ROOT / "runs")
    ap.add_argument("--pred_dir", type=Path, default=REPO_ROOT / "predictions")
    ap.add_argument("--eval_only", action="store_true")
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--eval_batch_size", type=int, default=16)
    ap.add_argument("--warmup_ratio", type=float, default=0.1)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--max_input_len", type=int, default=1024)
    ap.add_argument("--max_target_len", type=int, default=128)
    ap.add_argument("--num_beams", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_train_samples", type=int, default=None)
    ap.add_argument("--no_fp16", action="store_true")
    ap.add_argument("--no_grad_ckpt", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    set_seed(args.seed)
    use_cuda = torch.cuda.is_available()
    device = "cuda" if use_cuda else "cpu"
    fp16 = use_cuda and not args.no_fp16
    grad_ckpt = use_cuda and not args.no_grad_ckpt
    n_gpus = torch.cuda.device_count() if use_cuda else 0
    if n_gpus > 1:
        gpu_name = f"{torch.cuda.get_device_name(0)} x{n_gpus}"
    elif n_gpus == 1:
        gpu_name = torch.cuda.get_device_name(0)
    else:
        gpu_name = "CPU"

    test_path = args.samsum_dir / "test.jsonl"
    test_rows = read_jsonl(test_path)
    test_sha = sha256_file(test_path)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model_name)
    n_params = sum(p.numel() for p in model.parameters())
    model_label = clean_ref(args.model_name)
    print(f"{args.out_name}: {model_label}, params={n_params:,}, device={gpu_name}, fp16={fp16}")

    run_dir = args.runs_dir / args.out_name
    ckpt_dir = run_dir / "checkpoints"
    best_dir = run_dir / "best"
    best_ref = saved_ckpt_ref(best_dir, args.runs_dir, args.out_name)
    train_hours = 0.0
    eff_batch = args.batch_size * args.grad_accum * (n_gpus if n_gpus > 0 else 1)

    if not args.eval_only:
        train_rows = read_jsonl(args.samsum_dir / "train.jsonl")
        val_rows = read_jsonl(args.samsum_dir / "validation.jsonl")
        if args.max_train_samples:
            train_rows = train_rows[: args.max_train_samples]

        train_ds = SamSumDataset(train_rows, tokenizer, args.max_input_len, args.max_target_len)
        val_ds = SamSumDataset(val_rows, tokenizer, args.max_input_len, args.max_target_len)

        train_args = Seq2SeqTrainingArguments(
            output_dir=str(ckpt_dir),
            eval_strategy="epoch",
            save_strategy="epoch",
            save_total_limit=1,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            learning_rate=args.lr,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.eval_batch_size,
            gradient_accumulation_steps=args.grad_accum,
            num_train_epochs=args.epochs,
            warmup_ratio=args.warmup_ratio,
            weight_decay=args.weight_decay,
            fp16=fp16,
            gradient_checkpointing=grad_ckpt,
            gradient_checkpointing_kwargs={"use_reentrant": False} if grad_ckpt else None,
            seed=args.seed,
            data_seed=args.seed,
            logging_steps=100,
            report_to=[],
            save_safetensors=True,
            disable_tqdm=True,
        )

        resume_ckpt = get_last_checkpoint(str(ckpt_dir)) if (args.resume and ckpt_dir.is_dir()) else None
        if resume_ckpt:
            print(f"resuming from {Path(resume_ckpt).name}")

        trainer = Seq2SeqTrainer(
            model=model,
            args=train_args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            processing_class=tokenizer,
            data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
        )

        t0 = time.perf_counter()
        trainer.train(resume_from_checkpoint=resume_ckpt)
        train_hours = (time.perf_counter() - t0) / 3600.0

        best_dir.mkdir(parents=True, exist_ok=True)
        trainer.save_model(str(best_dir))
        tokenizer.save_pretrained(str(best_dir))
        model = trainer.model
        if ckpt_dir.is_dir():
            shutil.rmtree(ckpt_dir, ignore_errors=True)
        print(f"train done in {train_hours:.2f}h, saved {best_ref}")

    preds, sec_per_dlg = generate_test(
        model,
        tokenizer,
        test_rows,
        device,
        args.max_input_len,
        args.max_target_len,
        args.num_beams,
        args.eval_batch_size,
        fp16,
    )

    pred_path = args.pred_dir / f"{args.out_name}.jsonl"
    meta_path = args.pred_dir / f"{args.out_name}.meta.json"
    write_jsonl(pred_path, preds)

    meta = {
        "model": args.out_name,
        "backbone": model_label,
        "mode": "checkpoint_eval" if args.eval_only else "finetune",
        "checkpoint_source": model_label if args.eval_only else best_ref,
        "params": n_params,
        "gpu": gpu_name,
        "train_hours": round(train_hours, 3),
        "infer_sec_per_dialogue": round(sec_per_dlg, 4),
        "batch_size": args.eval_batch_size if args.eval_only else eff_batch,
        "seed": args.seed,
        "epochs": 0.0 if args.eval_only else args.epochs,
        "num_beams": args.num_beams,
        "fp16": fp16,
        "n_test": len(preds),
        "dataset_test_sha256": test_sha,
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"saved {pred_path.name} and {meta_path.name}")


if __name__ == "__main__":
    main()
