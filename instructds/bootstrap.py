import argparse
import json
from pathlib import Path

import numpy as np
from rouge_score import rouge_scorer

METRICS = ["rouge1", "rouge2", "rougeL"]


def load(path):
    scorer = rouge_scorer.RougeScorer(METRICS, use_stemmer=True)
    rows = json.loads(path.read_text(encoding="utf-8"))
    scores = [scorer.score(r["output"], r["generated_response"]) for r in rows]
    keys = [(r["instruction"], r["input"], r["output"]) for r in rows]
    return keys, 100 * np.array([[s[m].fmeasure for m in METRICS] for s in scores])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    keys, first = load(args.first)
    other_keys, second = load(args.second)
    if keys != other_keys:
        raise SystemExit("the two files do not hold the same test samples")

    groups = {}
    for i, key in enumerate(keys):
        groups.setdefault(key[1], []).append(i)
    difference = first - second
    sums = np.array([difference[g].sum(0) for g in groups.values()])
    sizes = np.array([len(g) for g in groups.values()])
    picks = np.random.default_rng(args.seed).integers(0, len(groups), (args.samples, len(groups)))
    means = sums[picks].sum(1) / sizes[picks].sum(1)[:, None]
    low, high = np.percentile(means, [2.5, 97.5], axis=0)

    print(f"{len(keys)} samples, {len(groups)} dialogues")
    for i, metric in enumerate(METRICS):
        print(f"{metric}: {first[:, i].mean():.2f} - {second[:, i].mean():.2f} = {difference[:, i].mean():+.2f} [{low[i]:+.2f}, {high[i]:+.2f}]")


if __name__ == "__main__":
    main()
