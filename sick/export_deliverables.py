import argparse
import hashlib
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sick_lib.common import SAMSUM_TEST, save_json
from sick_lib.data import read_jsonl, write_jsonl


def load(path):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return None


def rel_run_path(path, fallback):
    if not path:
        return fallback
    norm = str(path).replace("\\", "/")
    idx = norm.find("runs/")
    if idx != -1:
        return norm[idx:]
    if os.path.isabs(path) or norm.startswith("/"):
        return fallback
    return norm


def run_log(key, run_dir, metrics, ts):
    env = (ts or metrics or {}).get("environment", {})
    a = (ts or {}).get("args", {})
    world = (ts or {}).get("world_size", 1)
    deviations = []
    if ts:
        if a.get("optim") and a["optim"] != "adamw_torch":
            deviations.append(f"optimizer {a['optim']} (paper: Adam)")
        eff = a.get("total_batch_size")
        if eff and eff != 32:
            deviations.append(f"effective batch {eff} (paper: 32)")
        if a.get("epochs") != 20 or (ts.get("epochs_done") or 0) < 19.9:
            deviations.append(f"epochs run {ts.get('epochs_done')} of {a.get('epochs')} (paper: 20)")
        if a.get("lr") != 3e-6:
            deviations.append(f"lr {a.get('lr')} (paper: 3e-6)")
        if a.get("max_train_samples"):
            deviations.append(f"train subset {a['max_train_samples']} samples")
        if ts.get("resumed_from"):
            deviations.append("training resumed from a checkpoint (several sessions)")
    gen = (metrics or {}).get("generation", {})
    return {
        "model": key,
        "gpu": ", ".join(env.get("gpus", [])) or None,
        "n_gpus": world,
        "train_hours": None if not ts else round(ts["train_runtime_s"] / 3600, 2),
        "epochs_done": None if not ts else round(ts["epochs_done"], 2),
        "optimizer_steps": (ts or {}).get("global_step"),
        "per_device_batch_size": a.get("per_device_batch_size"),
        "grad_accumulation": (ts or {}).get("grad_acc"),
        "effective_batch_size": a.get("total_batch_size"),
        "seed": a.get("seed"),
        "learning_rate": a.get("lr"),
        "optimizer": a.get("optim"),
        "fp16": (ts or {}).get("fp16"),
        "params_train": (ts or {}).get("params_total"),
        "params_inference": (metrics or {}).get("params"),
        "peak_vram_train_gb_rank0": (ts or {}).get("peak_gpu_mem_gb_rank0"),
        "inference_seconds_per_dialogue": gen.get("seconds_per_dialogue"),
        "inference_gpu": gen.get("device"),
        "inference_batch_size": gen.get("batch_size"),
        "num_beams": gen.get("num_beams"),
        "inference_fp16": gen.get("fp16"),
        "pred_len_tokens_mean": (metrics or {}).get("pred_len_tokens_mean"),
        "libraries": {k: env.get(k) for k in ("python", "torch", "transformers", "accelerate")},
        "deviations_from_paper": deviations,
        "run_dir": rel_run_path(run_dir, f"runs/{key}"),
    }


def sha256_lf(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest()


def team_meta(key, run_dir, metrics, ts, n_test, samsum_test):
    env = (ts or {}).get("environment", {})
    a = (ts or {}).get("args", {})
    gen = (metrics or {}).get("generation", {})
    gpus = env.get("gpus", [])
    train_gpu = (f"{len(gpus)} x {gpus[0]}" if len(set(gpus)) == 1 and len(gpus) > 1
                 else ", ".join(gpus)) or None
    return {
        "model": key,
        "backbone": a.get("model_name"),
        "mode": "finetune",
        "checkpoint_source": rel_run_path((metrics or {}).get("model_dir"), f"runs/{key}/final_model"),
        "params": (metrics or {}).get("params"),
        "params_train": (ts or {}).get("params_total"),
        "gpu": train_gpu,
        "train_hours": None if not ts else round(ts["train_runtime_s"] / 3600, 3),
        "infer_sec_per_dialogue": gen.get("seconds_per_dialogue"),
        "infer_gpu": (metrics or {}).get("environment", {}).get("gpus", [None])[0] if gen.get("device") == "cuda"
        else gen.get("device"),
        "batch_size": a.get("total_batch_size"),
        "infer_batch_size": gen.get("batch_size"),
        "seed": a.get("seed"),
        "epochs": None if not ts else round(ts["epochs_done"], 2),
        "num_beams": gen.get("num_beams"),
        "fp16": gen.get("fp16"),
        "train_fp16": (ts or {}).get("fp16"),
        "input_field": (metrics or {}).get("input_field"),
        "n_test": n_test,
        "dataset_test_sha256": sha256_lf(samsum_test) if samsum_test else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="KEY=run_dir, KEY becomes the file name")
    ap.add_argument("--samsum_test", default=SAMSUM_TEST, help="checks ids and order against SAMSum test")
    ap.add_argument("--pred_dir", default="../predictions")
    ap.add_argument("--log_dir", default="results")
    args = ap.parse_args()

    test_ids = [r["id"] for r in read_jsonl(args.samsum_test)] if args.samsum_test else None
    logs = []
    for spec in args.run:
        key, _, run_dir = spec.partition("=")
        rows = read_jsonl(os.path.join(run_dir, "eval", "predictions.jsonl"))
        if test_ids is not None:
            pos = {i: k for k, i in enumerate(test_ids)}
            rows.sort(key=lambda r: pos.get(r["id"], len(pos)))
        write_jsonl(os.path.join(args.pred_dir, f"{key}.jsonl"),
                    ({"id": r["id"], "summary": r["prediction"]} for r in rows))
        metrics = load(os.path.join(run_dir, "eval", "metrics.json"))
        ts = load(os.path.join(run_dir, "train_summary.json"))
        log = run_log(key, run_dir, metrics, ts)
        logs.append(log)
        save_json(os.path.join(args.pred_dir, f"{key}.meta.json"),
                  team_meta(key, run_dir, metrics, ts, len(rows), args.samsum_test))
        os.makedirs(args.log_dir, exist_ok=True)
        save_json(os.path.join(args.log_dir, f"run_log_{key}.json"), log)
        src = os.path.join(run_dir, "eval", "paper_script_output.txt")
        if os.path.exists(src):
            shutil.copyfile(src, os.path.join(args.log_dir, f"paper_script_{key}.txt"))

    def f(x):
        return "-" if x is None else str(x)
    md = ["# Nhật ký chạy (mẫu chung của nhóm)", "",
          "| Mô hình | GPU | Giờ train | Epoch | Batch/GPU × GPU × tích luỹ | Seed | Tham số (train / suy luận) "
          "| Suy luận (s/hội thoại) | Beam | Khác paper |", "|---|---|---|---|---|---|---|---|---|---|"]
    for g in logs:
        bs = (f"{g['per_device_batch_size']} × {g['n_gpus']} × {g['grad_accumulation']}"
              if g["per_device_batch_size"] else "-")
        params = " / ".join(f"{p / 1e6:.1f}M" if p else "-" for p in (g["params_train"], g["params_inference"]))
        md.append(f"| {g['model']} | {f(g['gpu'])} | {f(g['train_hours'])} | {f(g['epochs_done'])} | {bs} | "
                  f"{f(g['seed'])} | {params} | {f(g['inference_seconds_per_dialogue'])} | {f(g['num_beams'])} | "
                  f"{'; '.join(g['deviations_from_paper']) or 'không'} |")
    with open(os.path.join(args.log_dir, "run_logs.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
