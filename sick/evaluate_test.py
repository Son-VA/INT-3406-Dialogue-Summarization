import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sick_lib.common import environment_info, save_json, sent_newlines
from sick_lib.data import read_jsonl, write_jsonl
from sick_lib.metrics import bertscore, rouge_scores

from transformers import AutoTokenizer, BartForConditionalGeneration


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--input_field", default="input_text", help="input_text (SICK/SICK++) or dialogue (base)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--num_beams", type=int, default=20)
    ap.add_argument("--max_length", type=int, default=100)
    ap.add_argument("--encoder_max_len", type=int, default=1024)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--fp16", action="store_true", help="half-precision weights for generation (faster)")
    ap.add_argument("--max_samples", type=int, default=None)
    ap.add_argument("--bertscore_model", default="bert-base-uncased")
    ap.add_argument("--bertscore_num_layers", type=int, default=None, help="only for non-standard models")
    ap.add_argument("--skip_bertscore", action="store_true")
    ap.add_argument("--name", default=None, help="label used in reports (default: folder name)")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    model = BartForConditionalGeneration.from_pretrained(args.model_dir).to(device).eval()
    if args.fp16 and device == "cuda":
        model.half()
    rows = read_jsonl(os.path.join(args.data_dir, f"{args.split}.jsonl"))
    if args.max_samples:
        rows = rows[: args.max_samples]
    gen_kwargs = {"num_beams": args.num_beams, "max_length": args.max_length}

    texts = [r[args.input_field] for r in rows]
    order = np.argsort([-len(t) for t in texts])
    preds = [None] * len(rows)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        for start in range(0, len(order), args.batch_size):
            idx = order[start:start + args.batch_size]
            enc = tok([texts[i] for i in idx], truncation=True, max_length=args.encoder_max_len,
                      padding=True, return_tensors="pt").to(device)
            out = model.generate(**enc, **gen_kwargs)
            dec = tok.batch_decode(out, skip_special_tokens=True, clean_up_tokenization_spaces=True)
            for i, d in zip(idx, dec):
                preds[i] = d.strip()
    if device == "cuda":
        torch.cuda.synchronize()
    gen_seconds = time.perf_counter() - t0
    peak = round(torch.cuda.max_memory_allocated() / 1024 ** 3, 2) if device == "cuda" else None

    refs = [r["summary"] for r in rows]
    refs_upstream = tok.batch_decode(tok(text_target=refs, truncation=True, max_length=args.max_length)["input_ids"],
                                     skip_special_tokens=True, clean_up_tokenization_spaces=True)
    n_ref_changed = sum(a.strip() != b.strip() for a, b in zip(refs, refs_upstream))
    rouge = rouge_scores(preds, refs_upstream)
    rouge_raw = rouge_scores(preds, refs)["aggregate"]
    metrics = {
        "name": args.name or os.path.basename(os.path.dirname(os.path.abspath(args.model_dir))),
        "model_dir": args.model_dir, "split": args.split, "n": len(rows), "input_field": args.input_field,
        "params": sum(p.numel() for p in model.parameters()),
        "rouge": rouge["aggregate"],
        "rouge_raw_reference": rouge_raw,
        "references_changed_by_tokenizer_roundtrip": n_ref_changed,
        "generation": {**gen_kwargs, "batch_size": args.batch_size, "fp16": bool(args.fp16 and device == "cuda"),
                       "seconds_total": round(gen_seconds, 1),
                       "seconds_per_dialogue": round(gen_seconds / max(len(rows), 1), 4),
                       "peak_gpu_mem_gb": peak, "device": device},
        "pred_len_words_mean": round(float(np.mean([len(p.split()) for p in preds])), 2),
        "ref_len_words_mean": round(float(np.mean([len(r.split()) for r in refs])), 2),
        "pred_len_tokens_mean": round(float(np.mean([len(x) for x in tok(preds, add_special_tokens=False)["input_ids"]])), 2),
        "ref_len_tokens_mean": round(float(np.mean([len(x) for x in tok(refs, add_special_tokens=False)["input_ids"]])), 2),
        "environment": environment_info(),
    }
    per_bs = None
    if not args.skip_bertscore:
        t1 = time.perf_counter()
        bs = bertscore(preds, refs_upstream, model_type=args.bertscore_model, device=device,
                       num_layers=args.bertscore_num_layers)
        per_bs = bs.pop("per_sample_f1")
        bs["seconds"] = round(time.perf_counter() - t1, 1)
        metrics["bertscore"] = bs

    out_rows = []
    for k, r in enumerate(rows):
        item = {"id": r["id"], "dialogue": r["dialogue"], "input_text": r.get(args.input_field),
                "reference": r["summary"], "prediction": preds[k],
                **{f"r_{m}": round(v, 2) for m, v in rouge["per_sample"][k].items()}}
        if per_bs is not None:
            item["bertscore_f1"] = per_bs[k]
        out_rows.append(item)
    write_jsonl(os.path.join(args.out_dir, "predictions.jsonl"), out_rows)
    save_json(os.path.join(args.out_dir, "metrics.json"), metrics)
    with open(os.path.join(args.out_dir, "paper_script_output.txt"), "w", encoding="utf-8") as f:
        f.write(f"num_beams: {args.num_beams}\n")
        for k in ("rouge1", "rouge2", "rougeL", "rougeLsum"):
            f.write(f" {k}: {metrics['rouge'][k]['mid']}\n")
        if "bertscore" in metrics:
            f.write(f" bert-score: {metrics['bertscore']['f1'] / 100}\n")
        f.write("\n")
        for p in preds:
            f.write(" ".join(sent_newlines(p).split("\n")) + "\n")


if __name__ == "__main__":
    main()
