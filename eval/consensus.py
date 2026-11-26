import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

from rouge_score import rouge_scorer

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from eval.io_utils import SAMSUM_TEST, load_pred_map, read_jsonl, sha256_file, write_jsonl


def select_by_rouge(ids, names, pred_maps, metric):
    # Pick the candidate with highest total similarity against the other models' summaries.
    scorer = rouge_scorer.RougeScorer([metric], use_stemmer=True)
    chosen, counts = [], Counter()

    for sid in ids:
        cands = [m[sid] for m in pred_maps]
        best_i, best_score = 0, -1.0
        for i in range(len(cands)):
            score = sum(
                scorer.score(cands[j], cands[i])[metric].fmeasure
                for j in range(len(cands))
                if j != i
            )
            if score > best_score:
                best_score, best_i = score, i
        chosen.append({"id": sid, "summary": cands[best_i]})
        counts[names[best_i]] += 1

    return chosen, counts


def select_by_bertscore(ids, names, pred_maps, model_type, device, batch_size):
    from bert_score import score as bert_score_fn

    n = len(pred_maps)
    pair_scores = {}
    for i in range(n):
        for j in range(i + 1, n):
            _, _, f1 = bert_score_fn(
                [pred_maps[i][sid] for sid in ids],
                [pred_maps[j][sid] for sid in ids],
                lang="en",
                model_type=model_type,
                device=device,
                batch_size=batch_size,
                verbose=False,
            )
            vals = f1.tolist()
            pair_scores[(i, j)] = vals
            pair_scores[(j, i)] = vals

    chosen, counts = [], Counter()
    for idx, sid in enumerate(ids):
        best_i, best_score = 0, -1.0
        for i in range(n):
            total = sum(pair_scores[(i, j)][idx] for j in range(n) if j != i)
            if total > best_score:
                best_score, best_i = total, i
        chosen.append({"id": sid, "summary": pred_maps[best_i][sid]})
        counts[names[best_i]] += 1

    return chosen, counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", type=Path, default=SAMSUM_TEST)
    ap.add_argument("--preds", nargs="+", type=Path, required=True)
    ap.add_argument("--metric", choices=["rouge1", "rouge2", "rougeL", "bertscore"], default="rouge1")
    ap.add_argument("--bertscore_model", default="roberta-large")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "predictions" / "consensus.jsonl")
    args = ap.parse_args()

    if len(args.preds) < 3:
        raise SystemExit("need at least 3 prediction files")

    test_rows = read_jsonl(args.test)
    ids = [str(r["id"]) for r in test_rows]
    test_sha = sha256_file(args.test)

    names = [p.stem for p in args.preds]
    pred_maps = [load_pred_map(p) for p in args.preds]
    for name, pmap in zip(names, pred_maps):
        missing = [sid for sid in ids if sid not in pmap]
        if missing:
            raise SystemExit(f"{name}: missing {len(missing)} test ids")

    t0 = time.perf_counter()
    if args.metric == "bertscore":
        import torch

        use_cuda = torch.cuda.is_available()
        bs_device = "cuda" if use_cuda else "cpu"
        batch_used = 64
        gpu_name = torch.cuda.get_device_name(0) if use_cuda else "CPU"
        chosen, counts = select_by_bertscore(ids, names, pred_maps, args.bertscore_model, bs_device, batch_used)
    else:
        gpu_name = "CPU"
        batch_used = 1
        chosen, counts = select_by_rouge(ids, names, pred_maps, args.metric)
    elapsed = time.perf_counter() - t0

    write_jsonl(args.out, chosen)
    meta = {
        "model": args.out.stem,
        "backbone": "consensus:" + "+".join(names),
        "mode": "consensus",
        "checkpoint_source": None,
        "params": 0,
        "gpu": gpu_name,
        "train_hours": 0.0,
        "infer_sec_per_dialogue": round(elapsed / len(ids), 6),
        "batch_size": batch_used,
        "seed": None,
        "n_test": len(chosen),
        "dataset_test_sha256": test_sha,
        "selection_counts": dict(counts),
    }
    args.out.with_suffix(".meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"saved {args.out.name} ({len(chosen)} lines, {elapsed:.2f}s) picks={dict(counts)}")


if __name__ == "__main__":
    main()
