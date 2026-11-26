import argparse
import importlib.metadata
import json
import statistics
import sys
from pathlib import Path

import nltk
import numpy as np
from rouge_score import rouge_scorer, scoring

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from eval.io_utils import SAMSUM_TEST, load_pred_map, read_jsonl, sha256_file

CANONICAL_MODELS = [
    ("lead3", "Lead-3"),
    ("longest3", "Longest-3"),
    ("bart_base", "BART-base"),
    ("bart_large", "BART-large"),
    ("sbart", "S-BART"),
    ("sick", "SICK"),
    ("sickpp", "SICK++"),
    ("instructds", "InstructDS"),
]

_PUNKT_READY = False


def ensure_punkt():
    global _PUNKT_READY
    if _PUNKT_READY:
        return
    for res in ("punkt", "punkt_tab"):
        try:
            nltk.data.find(f"tokenizers/{res}")
        except LookupError:
            nltk.download(res, quiet=True)
    nltk.sent_tokenize("Hello world. Second sentence.")
    _PUNKT_READY = True


def sent_newlines(text):
    ensure_punkt()
    cleaned = text.strip()
    if not cleaned:
        return ""
    return "\n".join(nltk.sent_tokenize(cleaned))


def count_speakers(dialogue):
    names = set()
    for line in dialogue.replace("\r\n", "\n").split("\n"):
        if ":" in line:
            name = line.split(":", 1)[0].strip()
            # Cap speaker length at 40 chars to ignore colons inside URLs or timestamps.
            if name and len(name) <= 40:
                names.add(name)
    return len(names)


def load_aligned(pred_path, test_rows):
    pred_map = load_pred_map(pred_path)
    test_ids = [str(r["id"]) for r in test_rows]
    missing = [sid for sid in test_ids if sid not in pred_map]
    extra = [sid for sid in pred_map if sid not in set(test_ids)]
    if missing or extra:
        raise ValueError(f"{pred_path.name}: missing {len(missing)} ids, extra {len(extra)} ids")
    return [pred_map[sid] for sid in test_ids]


def compute_rouge(preds, refs, seed=0):
    # Use ROUGE-Lsum (sentence-split) and Bootstrap mid to match standard multi-sentence evaluation.
    metrics = ("rouge1", "rouge2", "rougeL", "rougeLsum")
    scorer = rouge_scorer.RougeScorer(list(metrics), use_stemmer=True)
    np.random.seed(seed)
    agg = scoring.BootstrapAggregator()

    per_sample = []
    for pred, ref in zip(preds, refs):
        scores = scorer.score(sent_newlines(ref), sent_newlines(pred))
        agg.add_scores(scores)
        per_sample.append({k: scores[k].fmeasure * 100.0 for k in metrics})

    res = agg.aggregate()
    summary = {
        k: {
            "mid": round(res[k].mid.fmeasure * 100.0, 2),
            "mean": round(float(np.mean([row[k] for row in per_sample])), 2),
        }
        for k in metrics
    }
    return summary, per_sample


def compute_bertscore(preds, refs, model_type):
    import bert_score

    (_, _, f1), hash_code = bert_score.score(
        preds,
        refs,
        lang="en",
        model_type=model_type,
        rescale_with_baseline=False,
        return_hash=True,
        verbose=False,
    )
    return {
        "model_type": model_type,
        "rescale_with_baseline": False,
        "version": bert_score.__version__,
        "hash_code": hash_code,
        "f1": round(float(f1.mean().item()) * 100.0, 2),
    }


def compute_breakdown(per_sample, dialogues):
    lengths = [len(d.split()) for d in dialogues]
    med_len = statistics.median(lengths)
    speakers = [count_speakers(d) for d in dialogues]

    buckets = {
        "speakers_2": [i for i, sp in enumerate(speakers) if sp <= 2],
        "speakers_3plus": [i for i, sp in enumerate(speakers) if sp >= 3],
        "len_short": [i for i, ln in enumerate(lengths) if ln < med_len],
        "len_long": [i for i, ln in enumerate(lengths) if ln >= med_len],
    }

    out = {"median_dialogue_words": med_len}
    for name, idxs in buckets.items():
        out[name] = {
            "n": len(idxs),
            "R1": round(float(np.mean([per_sample[i]["rouge1"] for i in idxs])), 2),
            "R2": round(float(np.mean([per_sample[i]["rouge2"] for i in idxs])), 2),
            "RL": round(float(np.mean([per_sample[i]["rougeLsum"] for i in idxs])), 2),
        }
    return out


def load_meta(pred_path):
    meta_path = pred_path.with_suffix(".meta.json")
    if meta_path.is_file():
        return json.loads(meta_path.read_text(encoding="utf-8"))
    return {}


def evaluate_one(pred_path, test_rows, test_sha, bertscore_model, skip_bertscore):
    meta = load_meta(pred_path)
    meta_sha = meta.get("dataset_test_sha256")
    if meta_sha and meta_sha != test_sha:
        raise ValueError(f"{pred_path.name}: test sha mismatch ({meta_sha[:12]} != {test_sha[:12]})")

    preds = load_aligned(pred_path, test_rows)
    refs = [r["summary"].strip() for r in test_rows]
    dialogues = [r["dialogue"] for r in test_rows]

    rouge_agg, per_sample = compute_rouge(preds, refs)
    avg_len = round(float(np.mean([len(p.split()) for p in preds])), 2)
    ref_avg_len = round(float(np.mean([len(r.split()) for r in refs])), 2)
    breakdown = compute_breakdown(per_sample, dialogues)
    bs = None if skip_bertscore else compute_bertscore(preds, refs, bertscore_model)

    key = pred_path.stem
    display_map = dict(CANONICAL_MODELS)
    return {
        "model": key,
        "display_name": display_map.get(key, key),
        "pred_file": pred_path.name,
        "n_test": len(test_rows),
        "rouge_score_version": importlib.metadata.version("rouge_score"),
        "rouge_l_variant": "rougeLsum",
        "rouge": rouge_agg,
        "bertscore": bs,
        "avg_len_tokens": avg_len,
        "ref_avg_len_tokens": ref_avg_len,
        "breakdown": breakdown,
        "meta": meta,
    }


def format_params(n):
    if n is None:
        return "-"
    if n == 0:
        return "0"
    if n >= 1_000_000_000:
        return f"{n / 1e9:.2f}B"
    if n >= 1_000_000:
        return f"{n / 1e6:.1f}M"
    return str(n)


def render_table2(results_by_key, test_sha, bertscore_model, n_test):
    ref_len = (
        f"{next(iter(results_by_key.values()))['ref_avg_len_tokens']:.2f}"
        if results_by_key
        else "-"
    )
    lines = [
        f"# Bảng 2: So sánh các hệ thống trên tập test SAMSum ({n_test} hội thoại)",
        "",
        f"- Tập test SHA256: `{test_sha}`",
        "- ROUGE: gói `rouge_score` (`use_stemmer=True`), cột R-L là `rougeLsum` (F1 x 100, Bootstrap mid).",
        f"- BERTScore: `{bertscore_model}`, không rescale (F1 x 100).",
        f"- Độ dài TB: số token tách theo khoảng trắng (tham chiếu TB: {ref_len}).",
        "",
        "| Hệ thống | R-1 | R-2 | R-Lsum | BERTScore F1 (không rescale) | Độ dài TB | Số tham số | Giờ train | Giây/hội thoại | GPU |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]

    ordered = [k for k, _ in CANONICAL_MODELS]
    extras = [k for k in sorted(results_by_key) if k not in ordered]
    display_map = dict(CANONICAL_MODELS)

    for key in ordered + extras:
        if key not in results_by_key:
            lines.append(f"| {display_map.get(key, key)} | | | | | | | | | |")
            continue
        r = results_by_key[key]
        rg = r["rouge"]
        bs_val = f"{r['bertscore']['f1']:.2f}" if r["bertscore"] else "-"
        meta = r["meta"]
        params = format_params(meta.get("params"))
        train_h = f"{meta['train_hours']:.2f}" if meta.get("train_hours") is not None else "-"
        inf_s = f"{meta['infer_sec_per_dialogue']:.4f}" if meta.get("infer_sec_per_dialogue") is not None else "-"
        gpu = meta.get("gpu") or "-"
        lines.append(
            f"| {r['display_name']} | {rg['rouge1']['mid']:.2f} | {rg['rouge2']['mid']:.2f} | "
            f"{rg['rougeLsum']['mid']:.2f} | {bs_val} | {r['avg_len_tokens']:.2f} | "
            f"{params} | {train_h} | {inf_s} | {gpu} |"
        )

    if results_by_key:
        bd0 = next(iter(results_by_key.values()))["breakdown"]
        med = bd0["median_dialogue_words"]
        lines.extend(
            [
                "",
                "## Tách ROUGE theo số người nói và độ dài hội thoại",
                "",
                f"- Số người nói: 2 người (n={bd0['speakers_2']['n']}) vs >=3 người (n={bd0['speakers_3plus']['n']}).",
                f"- Độ dài hội thoại: <{med:g} từ (n={bd0['len_short']['n']}) vs >={med:g} từ (n={bd0['len_long']['n']}).",
                "",
                "| Hệ thống | 2 người nói (R-1 / R-2 / R-Lsum) | >=3 người nói (R-1 / R-2 / R-Lsum) | Hội thoại ngắn (R-1 / R-2 / R-Lsum) | Hội thoại dài (R-1 / R-2 / R-Lsum) |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for key in ordered + extras:
            if key not in results_by_key:
                continue
            r = results_by_key[key]
            bd = r["breakdown"]
            fmt = lambda b: f"{b['R1']:.2f} / {b['R2']:.2f} / {b['RL']:.2f}"
            lines.append(
                f"| {r['display_name']} | {fmt(bd['speakers_2'])} | {fmt(bd['speakers_3plus'])} | "
                f"{fmt(bd['len_short'])} | {fmt(bd['len_long'])} |"
            )

    hashes = {
        r["bertscore"]["hash_code"]
        for r in results_by_key.values()
        if r["bertscore"] and r["bertscore"].get("hash_code")
    }
    if hashes:
        lines.extend(["", f"BERTScore hash: `{', '.join(sorted(hashes))}`"])

    return "\n".join(lines) + "\n"


def run_sanity_check(test_rows):
    refs = [r["summary"].strip() for r in test_rows]
    rouge_agg, _ = compute_rouge(refs, refs)
    for metric, vals in rouge_agg.items():
        assert vals["mid"] == 100.0 and vals["mean"] == 100.0, f"{metric}: {vals}"
    print("sanity check: 100.00 ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", type=Path, default=SAMSUM_TEST)
    ap.add_argument("--pred", type=Path, default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--pred_dir", type=Path, default=REPO_ROOT / "predictions")
    ap.add_argument("--sanity_check", action="store_true")
    ap.add_argument("--bertscore_model", default="roberta-large")
    ap.add_argument("--skip_bertscore", action="store_true")
    ap.add_argument("--out_json", type=Path, default=None)
    ap.add_argument("--out_table", type=Path, default=None)
    args = ap.parse_args()

    test_rows = read_jsonl(args.test)
    test_sha = sha256_file(args.test)

    if args.sanity_check:
        run_sanity_check(test_rows)
        if not args.pred and not args.all:
            return

    if not args.pred and not args.all:
        raise SystemExit("pass --pred, --all or --sanity_check")

    pred_files = [args.pred] if args.pred else sorted(args.pred_dir.glob("*.jsonl"))
    if not pred_files:
        raise SystemExit(f"no jsonl files found in {args.pred_dir}")

    results_by_key = {}
    for pf in pred_files:
        res = evaluate_one(pf, test_rows, test_sha, args.bertscore_model, args.skip_bertscore)
        results_by_key[res["model"]] = res
        rg = res["rouge"]
        bs_str = f" | BS-F1 {res['bertscore']['f1']:.2f}" if res["bertscore"] else ""
        print(
            f"{res['display_name']}: R-1 {rg['rouge1']['mid']:.2f} | R-2 {rg['rouge2']['mid']:.2f} | "
            f"R-Lsum {rg['rougeLsum']['mid']:.2f}{bs_str} | len {res['avg_len_tokens']:.2f}"
        )

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "test_file": args.test.name,
            "test_sha256": test_sha,
            "rouge_l_variant": "rougeLsum",
            "bertscore_model": args.bertscore_model,
            "bertscore_rescale": False,
            "systems": results_by_key,
        }
        args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"saved {args.out_json.name}")

    if args.out_table:
        args.out_table.parent.mkdir(parents=True, exist_ok=True)
        md = render_table2(results_by_key, test_sha, args.bertscore_model, len(test_rows))
        args.out_table.write_text(md, encoding="utf-8")
        print(f"saved {args.out_table.name}")


if __name__ == "__main__":
    main()
