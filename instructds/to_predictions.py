import argparse
import json
from pathlib import Path


def norm(text):
    return text.replace("\r\n", "\n").replace("\r", "\n").strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("generated", type=Path)
    parser.add_argument("original_test", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    generated = json.loads(args.generated.read_text(encoding="utf-8"))
    test = [json.loads(line) for line in args.original_test.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(generated) != len(test):
        raise SystemExit(f"{len(generated)} generated summaries for {len(test)} test dialogues")
    for g, t in zip(generated, test):
        if norm(g["input"]) != norm(t["dialogue"]):
            raise SystemExit(f"dialogue differs from the original at id {t['id']}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for g, t in zip(generated, test):
            f.write(json.dumps({"id": t["id"], "summary": g["generated_response"]}, ensure_ascii=False) + "\n")
    print(f"{len(test)} lines written to {args.output}")


if __name__ == "__main__":
    main()
