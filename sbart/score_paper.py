import argparse
import json
from pathlib import Path

from rouge import Rouge


def read_texts(path):
    file_path = Path(path)
    if file_path.suffix.lower() == ".jsonl":
        with file_path.open(encoding="utf-8") as f:
            return [json.loads(line)["summary"].strip() for line in f if line.strip()]
    with file_path.open(encoding="utf-8") as f:
        return [line.rstrip("\n").strip() for line in f]


def sanitize_hyp(text):
    parts = [" ".join(chunk.split()) for chunk in text.split(".") if chunk.strip()]
    if not text or not parts:
        return "[NULL]"
    return text

# Scoring ROUGE 1, 2, L
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hyp", required=True)
    parser.add_argument("--ref", default="sbart/data/test.target")
    parser.add_argument("--out_json", default=None)
    args = parser.parse_args()

    hyps = [sanitize_hyp(text) for text in read_texts(args.hyp)]
    refs = read_texts(args.ref)
    if len(hyps) != len(refs):
        raise ValueError(f"Length mismatch: {len(hyps)} hypotheses vs {len(refs)} references")

    scores = Rouge().get_scores(hyps, refs, avg=True)
    report = {}
    for key in ("rouge-1", "rouge-2", "rouge-l"):
        report[key] = {
            "f": round(scores[key]["f"] * 100.0, 2),
            "p": round(scores[key]["p"] * 100.0, 2),
            "r": round(scores[key]["r"] * 100.0, 2),
        }
        print(
            f"{key}: F={report[key]['f']:.2f} P={report[key]['p']:.2f} R={report[key]['r']:.2f}"
        )

    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
