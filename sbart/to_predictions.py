import argparse
import hashlib
import json
import re
from pathlib import Path

HEX_RUN_RE = re.compile(r"(?:\\x[0-9a-fA-F]{2})+")

# Avoid escaped UTF-8 texts, format back -> normal UTF-8
def unescape_legacy_utf8(text):
    def decode_run(match):
        raw = bytes.fromhex(match.group(0).replace("\\x", ""))
        return raw.decode("utf-8", errors="replace")

    cleaned = HEX_RUN_RE.sub(decode_run, text)
    cleaned = cleaned.replace("\\'", "'").replace('\\"', '"').replace("\\\\", "\\")
    return cleaned.strip()


def load_test_rows(test_path):
    path = Path(test_path)
    if path.suffix.lower() == ".jsonl":
        with path.open(encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def sha256_lf(path):
    data = Path(path).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()

# Verify the number of fields in prediction txt & convert to jsonl and meta.json
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gen_txt", required=True)
    parser.add_argument("--test_file", default="data/samsum/test.jsonl")
    parser.add_argument("--out_jsonl", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--backbone", default="facebook/bart-base")
    parser.add_argument("--mode", default="finetune")
    parser.add_argument("--checkpoint_source", default="runs/sbart/best")
    parser.add_argument("--params", type=int, default=180801294)
    parser.add_argument("--gpu", default="Tesla T4")
    parser.add_argument("--train_hours", type=float, default=None)
    parser.add_argument("--infer_sec_per_dialogue", type=float, default=None)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=float, default=None)
    parser.add_argument("--num_beams", type=int, default=1)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--test_sha_file", default=None)
    args = parser.parse_args()

    gen_lines = Path(args.gen_txt).read_text(encoding="utf-8").splitlines()
    test_rows = load_test_rows(args.test_file)
    if len(gen_lines) != len(test_rows):
        raise ValueError(f"Line count mismatch: {len(gen_lines)} predictions vs {len(test_rows)} test rows")

    out_jsonl = Path(args.out_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    empty_count = 0
    with out_jsonl.open("w", encoding="utf-8", newline="\n") as f:
        for row, pred in zip(test_rows, gen_lines):
            summary = unescape_legacy_utf8(pred)
            if not summary:
                empty_count += 1
            f.write(json.dumps({"id": str(row["id"]), "summary": summary}, ensure_ascii=False) + "\n")

    sha_target = Path(args.test_sha_file) if args.test_sha_file else Path(args.test_file)
    meta = {
        "model": args.model,
        "backbone": args.backbone,
        "mode": args.mode,
        "checkpoint_source": args.checkpoint_source,
        "params": args.params,
        "gpu": args.gpu,
        "train_hours": round(args.train_hours, 4) if args.train_hours is not None else None,
        "infer_sec_per_dialogue": (
            round(args.infer_sec_per_dialogue, 4)
            if args.infer_sec_per_dialogue is not None
            else None
        ),
        "batch_size": args.batch_size,
        "seed": args.seed,
        "epochs": args.epochs,
        "num_beams": args.num_beams,
        "fp16": bool(args.fp16),
        "n_test": len(test_rows),
        "dataset_test_sha256": sha256_lf(sha_target),
    }
    meta_path = out_jsonl.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out_jsonl.name} and {meta_path.name} n={len(test_rows)} empty={empty_count}")


if __name__ == "__main__":
    main()
