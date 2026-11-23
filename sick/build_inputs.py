# Build SICK inputs (dialogue + commonsense) and SICK++ targets from SAMSum.
import argparse
import os
import sys

import numpy as np

# make sick_lib importable when the script is run from any folder
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sick_lib.common import SAMSUM_DIR, save_json, sha256_file
from sick_lib.data import (SPLITS, UPSTREAM_FIXED_TARGET_ID, SickInputBuilder, check_ids,
                           expected_files, locate, read_jsonl, write_jsonl)


def length_stats(tok, texts, limit):
    # Token length stats; counts texts longer than `limit`.
    lens = np.array([len(x) for x in tok(texts, add_special_tokens=True)["input_ids"]])
    return {"mean": round(float(lens.mean()), 1), "p50": int(np.percentile(lens, 50)),
            "p95": int(np.percentile(lens, 95)), "max": int(lens.max()),
            f"over_{limit}": int((lens > limit).sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samsum", default=SAMSUM_DIR, help="SAMSum jsonl folder (default: data/samsum in the repo)")
    ap.add_argument("--comet_dir", default="data/COMET_data")
    ap.add_argument("--variant", choices=["paracomet", "comet"], default="paracomet")
    ap.add_argument("--selector", choices=["sbert", "relation"], default="sbert",
                    help="sbert = upstream --use_sentence_transformer True (paper setting)")
    ap.add_argument("--relation", default="xIntent", help="only used with --selector relation")
    ap.add_argument("--supervision_relation", default="xIntent", help="only used with --selector relation")
    ap.add_argument("--out", default="data/sick_paracomet")
    ap.add_argument("--tokenizer", default=None, help="optional: report token lengths with this tokenizer")
    ap.add_argument("--drop_missing", action="store_true",
                    help="train/validation: drop dialogues without commonsense (subset run after "
                         "generate_commonsense.py --train_limit). Test must be complete.")
    args = ap.parse_args()

    # stop early if a commonsense file is missing
    print("Commonsense files:")
    for split in SPLITS:
        for key, rel in expected_files(args.variant, args.selector, split).items():
            if args.selector == "relation" and key in ("z", "w"):
                continue
            try:
                print(f"  [ok] {split:<10} {key:<8} {locate(args.comet_dir, rel)}")
            except FileNotFoundError as e:
                raise SystemExit(f"  [missing] {e}")

    builder = SickInputBuilder(args.comet_dir, args.variant, args.selector,
                               args.relation, args.supervision_relation)
    stats = {"args": vars(args), "splits": {}}

    # optional tokenizer, only used to report token lengths (with the two new tokens <I>, </I>)
    tok = None
    if args.tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.tokenizer)
        tok.add_special_tokens({"additional_special_tokens": ["<I>", "</I>"]})

    for split in SPLITS:
        # load SAMSum and the commonsense of this split, count ids without commonsense
        rows = read_jsonl(os.path.join(args.samsum, f"{split}.jsonl"))
        files = builder.load_split(split)
        ids = [r["id"] for r in rows]
        split_stats = {"n": len(rows)}
        for key, table in files.items():
            split_stats[f"ids_missing_in_{key}"] = check_ids(ids, table)

        # subset run: keep only dialogues that have commonsense (never drop test dialogues)
        if args.drop_missing and split != "test":
            keep = [r for r in rows if r["id"] in files["dialogue"]]
            split_stats["dropped_without_commonsense"] = len(rows) - len(keep)
            rows = keep
        elif split == "test" and split_stats.get("ids_missing_in_dialogue"):
            print(f"[warn] {split_stats['ids_missing_in_dialogue']} test dialogues have no commonsense "
                  "(they fall back to the raw dialogue)")

        # build the SICK input for every dialogue, and the SICK++ target for train
        out_rows = []
        for idx, r in enumerate(rows):
            item = dict(r)
            item["input_text"] = builder.build_input(split, r["id"], r["dialogue"])
            if split == "train":
                item["target_cs"] = builder.build_target(idx, r["id"])
            out_rows.append(item)
        write_jsonl(os.path.join(args.out, f"{split}.jsonl"), out_rows)
        split_stats["sha256"] = sha256_file(os.path.join(args.out, f"{split}.jsonl"))

        # token lengths: inputs over 1024 or summaries over 100 tokens get truncated in training
        if tok is not None:
            split_stats["tokens_input_text"] = length_stats(tok, [x["input_text"] for x in out_rows], 1024)
            split_stats["tokens_dialogue"] = length_stats(tok, [x["dialogue"] for x in out_rows], 1024)
            split_stats["tokens_summary"] = length_stats(tok, [x["summary"] for x in out_rows], 100)
            if split == "train":
                split_stats["tokens_target_cs"] = length_stats(tok, [x["target_cs"] for x in out_rows], 100)
        stats["splits"][split] = split_stats
        print(f"\n[{split}] {split_stats}")

        # the original code fixes the SICK++ target of one train sample (empty dialogue); report it
        if split == "train" and args.variant == "paracomet":
            hit = [x for x in out_rows if x["id"] == UPSTREAM_FIXED_TARGET_ID]
            stats["fixed_target_sample"] = (
                {"id": hit[0]["id"], "summary": hit[0]["summary"], "target_cs": hit[0]["target_cs"]} if hit else None)
            print(f"  upstream hard-codes the SICK++ target of train[6054] (= id {UPSTREAM_FIXED_TARGET_ID}, empty "
                  f"dialogue) to 'problem with presentation.': "
                  + (f"applied, summary {hit[0]['summary']!r}" if hit else "id not in this SAMSum copy"))

    # save the statistics and print one example to check by eye
    stats["builder_counters"] = dict(builder.stats)
    save_json(os.path.join(args.out, "build_stats.json"), stats)
    print("\ncounters:", dict(builder.stats))
    ex = read_jsonl(os.path.join(args.out, "train.jsonl"))[0]
    print("\n--- example input_text ---\n" + ex["input_text"])
    print("--- summary ---\n" + ex["summary"])
    print("--- target_cs (SICK++) ---\n" + ex.get("target_cs", ""))


if __name__ == "__main__":
    main()
