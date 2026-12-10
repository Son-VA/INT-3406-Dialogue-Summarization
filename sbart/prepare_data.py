import argparse
import json
import pickle
from pathlib import Path

SEP = " </s><s> " # Indicator of end of sentence -> begin of next one

# Separate spk turns
def split_utterances(dialogue):
    text = dialogue.replace(" |", " ")
    lines = text.split("\r\n")
    if len(lines) == 1:
        lines = text.split("\n")
    return lines


# Write one split as source / target plus a placeholder graph file, skip one-line dialogue
def convert(split, in_dir, out_dir):
    with open(in_dir / f"{split}.json", encoding="utf8") as f:
        data = json.load(f)

    sources, targets = [], []
    for item in data:
        lines = split_utterances(item["dialogue"])
        if len(lines) == 1:
            continue
        sources.append(SEP.join(lines))
        targets.append(item["summary"].strip("\n").replace("\r\nt", " "))

    with open(out_dir / f"{split}.source", "w", encoding="utf8", newline="\n") as f:
        f.writelines(s + "\n" for s in sources)
    with open(out_dir / f"{split}.target", "w", encoding="utf8", newline="\n") as f:
        f.writelines(t + "\n" for t in targets)

    # Placeholder for model without discourse graph, required for loader
    placeholder = [[0]] * len(sources)
    with open(out_dir / f"{split}_relation_adj.pkl", "wb") as f:
        pickle.dump(placeholder, f)

    print(split, len(sources))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_dir", default="corpus")
    parser.add_argument("--out_dir", default="sbart/data")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in ["train", "val", "test"]:
        convert(split, Path(args.in_dir), out_dir)


if __name__ == "__main__":
    main()