import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from eval.io_utils import SAMSUM_TEST, read_jsonl, sha256_file, write_jsonl


def split_turns(dialogue):
    text = dialogue.replace("\r\n", "\n").replace("\r", "\n")
    return [line.strip() for line in text.split("\n") if line.strip()]


def lead_3(dialogue):
    return " ".join(split_turns(dialogue)[:3])


def longest_3(dialogue):
    turns = split_turns(dialogue)
    if len(turns) <= 3:
        return " ".join(turns)
    top = sorted(sorted(range(len(turns)), key=lambda i: len(turns[i]), reverse=True)[:3])
    return " ".join(turns[i] for i in top)


def run_one(key, fn, rows, out_dir, test_sha):
    t0 = time.perf_counter()
    preds = [{"id": str(r["id"]), "summary": fn(r["dialogue"])} for r in rows]
    sec = (time.perf_counter() - t0) / len(preds)

    pred_path = out_dir / f"{key}.jsonl"
    write_jsonl(pred_path, preds)

    meta = {
        "model": key,
        "backbone": "extractive",
        "mode": "extractive",
        "checkpoint_source": None,
        "params": 0,
        "gpu": "CPU",
        "train_hours": 0.0,
        "infer_sec_per_dialogue": round(sec, 6),
        "batch_size": 1,
        "seed": None,
        "n_test": len(preds),
        "dataset_test_sha256": test_sha,
    }
    meta_path = out_dir / f"{key}.meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{key}: {len(preds)} lines written to {pred_path.name} ({sec:.6f}s/dialogue)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", type=Path, default=SAMSUM_TEST)
    ap.add_argument("--out_dir", type=Path, default=REPO_ROOT / "predictions")
    args = ap.parse_args()

    rows = read_jsonl(args.test)
    test_sha = sha256_file(args.test)
    run_one("lead3", lead_3, rows, args.out_dir, test_sha)
    run_one("longest3", longest_3, rows, args.out_dir, test_sha)


if __name__ == "__main__":
    main()
