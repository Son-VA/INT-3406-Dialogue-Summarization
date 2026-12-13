import argparse
import json
import pickle
from pathlib import Path

SEP = " </s><s> "


def load_split_rows(in_dir, split):
    json_path = in_dir / f"{split}.json"
    if json_path.is_file():
        with json_path.open(encoding="utf-8") as f:
            return json.load(f)
    jsonl_path = in_dir / f"{split}.jsonl"
    if jsonl_path.is_file():
        with jsonl_path.open(encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    raise FileNotFoundError(f"Missing {json_path} and {jsonl_path}")

# Split dialogues into utterance lines
def split_utterances(dialogue):
    text = dialogue.replace("|", " ")
    lines = text.split("\r\n")
    if len(lines) == 1:
        lines = text.split("\n")
    return [line.strip() for line in lines if line.strip()]


def clean_summary(summary):
    return summary.replace("\r\n", " ").replace("\n", " ").replace("\r", " ").strip()


# Export splits into .source & .target files, plus optional placeholder adj matrix
def convert(split, in_dir, out_dir, make_placeholder):
    data = load_split_rows(in_dir, split)
    sources = []
    targets = []
    dropped = 0
    for item in data:
        lines = split_utterances(item["dialogue"])
        if len(lines) == 1:
            dropped += 1
            continue
        sources.append(SEP.join(lines))
        targets.append(clean_summary(item["summary"]))

    with (out_dir / f"{split}.source").open("w", encoding="utf-8", newline="\n") as f:
        for line in sources:
            f.write(line + "\n")
    with (out_dir / f"{split}.target").open("w", encoding="utf-8", newline="\n") as f:
        for line in targets:
            f.write(line + "\n")

    if make_placeholder:
        placeholder = [[[0]] for _ in range(len(sources))]
        with (out_dir / f"{split}_relation_adj.pkl").open("wb") as f:
            pickle.dump(placeholder, f, protocol=4)

    print(split, len(sources), "dropped", dropped)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_dir", default="corpus")
    parser.add_argument("--out_dir", default="sbart/data")
    parser.add_argument("--make_placeholder", action="store_true")
    args = parser.parse_args()

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        convert(split, in_dir, out_dir, args.make_placeholder)


if __name__ == "__main__":
    main()
