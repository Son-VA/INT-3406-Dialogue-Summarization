import argparse

from rouge import Rouge


def read_lines(path):
    with open(path, encoding="utf8") as f:
        return [line.rstrip("\n") for line in f]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hyp", required=True)
    parser.add_argument("--ref", default="sbart/data/test.target")
    args = parser.parse_args()

    hyps = read_lines(args.hyp)
    refs = read_lines(args.ref)
    assert len(hyps) == len(refs), (len(hyps), len(refs))

    scores = Rouge().get_scores(hyps, refs, avg=True)
    for key in ["rouge-1", "rouge-2", "rouge-l"]:
        print(key, round(scores[key]["f"] * 100, 2))


if __name__ == "__main__":
    main()