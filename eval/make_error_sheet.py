import argparse
import csv
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from eval.io_utils import SAMSUM_TEST, load_pred_map, read_jsonl

ERROR_LABELS = [
    "thieu_thong_tin_chinh",
    "hallucination",
    "sai_nguoi_noi_tham_chieu",
    "sai_suy_luan_phu_dinh",
    "lap_thua",
    "khong_loi",
]


def parse_named_preds(items):
    models = []
    seen = set()
    for spec in items:
        if "=" not in spec:
            raise SystemExit(f"expected Name=path.jsonl, got {spec}")
        name, path_str = spec.split("=", 1)
        name = name.strip()
        if not name:
            raise SystemExit(f"empty model name in {spec}")
        if name in seen:
            raise SystemExit(f"duplicate model name '{name}'")
        seen.add(name)
        models.append((name, load_pred_map(Path(path_str))))
    if len(models) < 2:
        raise SystemExit("need at least 2 models")
    return models


def parse_labels(raw, sid):
    raw_labels = [x.strip() for x in raw.replace(";", ",").split(",") if x.strip()]
    if not raw_labels:
        raise SystemExit(f"id {sid}: ô nhãn rỗng ('{raw}')")
    labels = []
    for lbl in raw_labels:
        if lbl not in ERROR_LABELS:
            raise SystemExit(f"id {sid}: nhãn lạ '{lbl}'")
        if lbl not in labels:
            labels.append(lbl)
    if "khong_loi" in labels and len(labels) > 1:
        raise SystemExit(f"id {sid}: không thể gán 'khong_loi' cùng nhãn lỗi khác")
    return labels


def build_rows(samples, models, rng, annotators, split_name):
    names = [name for name, _ in models]
    lookup = dict(models)
    rows, keys = [], []

    for idx, item in enumerate(samples, start=1):
        sid = str(item["id"])
        order = names[:]
        rng.shuffle(order)

        row = {
            "stt": idx,
            "split": split_name,
            "annotator": "" if split_name == "calib" else annotators[(idx - 1) % len(annotators)],
            "id": sid,
            "dialogue": item["dialogue"],
            "reference": item["summary"],
        }
        key_entry = {"stt": idx, "split": split_name, "id": sid, "mapping": {}}

        for slot, model_name in enumerate(order, start=1):
            row[f"model_{slot}"] = lookup[model_name][sid]
            key_entry["mapping"][f"model_{slot}"] = model_name
        for slot in range(1, len(order) + 1):
            row[f"label_{slot}"] = ""
        row["note"] = ""

        rows.append(row)
        keys.append(key_entry)

    return rows, keys


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def cmd_build(args):
    test_rows = read_jsonl(args.test)
    models = parse_named_preds(args.preds)
    annotators = [a.strip() for a in args.annotators.split(",") if a.strip()]

    total = args.n_main + args.n_calib
    if total > len(test_rows):
        raise SystemExit(f"requested {total} samples > test size {len(test_rows)}")

    rng = random.Random(args.seed)
    chosen = rng.sample(test_rows, total)
    main_rows, main_keys = build_rows(chosen[: args.n_main], models, rng, annotators, "main")
    calib_rows, calib_keys = build_rows(chosen[args.n_main :], models, rng, annotators, "calib")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    main_path = args.out_dir / f"main_{args.n_main}.csv"
    write_csv(main_path, main_rows)

    for ann in annotators:
        per_ann = [{**r, "annotator": ann} for r in calib_rows]
        write_csv(args.out_dir / f"calib_{ann}.csv", per_ann)

    key_payload = {
        "seed": args.seed,
        "models": [name for name, _ in models],
        "labels": ERROR_LABELS,
        "entries": main_keys + calib_keys,
    }
    args.key_out.parent.mkdir(parents=True, exist_ok=True)
    args.key_out.write_text(json.dumps(key_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"wrote {main_path.name} ({len(main_rows)} rows)")
    print(f"wrote {len(annotators)} calibration files ({len(calib_rows)} rows each)")
    print(f"saved key to {args.key_out.name}")


def cmd_unblind(args):
    key_data = json.loads(args.key.read_text(encoding="utf-8"))
    key_map = {(e["split"], str(e["id"])): e["mapping"] for e in key_data["entries"]}

    counts = defaultdict(Counter)
    total_slots = 0
    empty_slots = 0
    unknown_ids = 0
    seen_ids = set()

    with args.labeled_csv.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("split") == "calib":
                continue
            sid = str(row["id"])
            if sid in seen_ids:
                raise SystemExit(f"duplicate id {sid} in {args.labeled_csv.name}")
            seen_ids.add(sid)
            mapping = key_map.get(("main", sid))
            if not mapping:
                unknown_ids += 1
                continue
            for slot_key, model_name in mapping.items():
                slot_num = slot_key.split("_")[-1]
                raw = row.get(f"label_{slot_num}", "").strip()
                if not raw:
                    empty_slots += 1
                    continue
                labels = parse_labels(raw, sid)
                total_slots += 1
                for lbl in labels:
                    counts[model_name][lbl] += 1

    main_ids = {sid for split, sid in key_map if split == "main"}
    missing_main = len(main_ids - seen_ids)
    if missing_main or unknown_ids or empty_slots:
        print(
            f"skipped {missing_main} missing main ids, {unknown_ids} unknown ids, {empty_slots} empty cells",
            file=sys.stderr,
        )

    lines = [
        "# Tổng hợp phân tích lỗi",
        "",
        f"Số lượt gán nhãn hợp lệ (tập main): {total_slots}",
        "",
        "| Mô hình | " + " | ".join(ERROR_LABELS) + " |",
        "| --- | " + " | ".join(["---:"] * len(ERROR_LABELS)) + " |",
    ]
    for model_name in key_data["models"]:
        vals = [str(counts[model_name][lbl]) for lbl in ERROR_LABELS]
        lines.append(f"| {model_name} | " + " | ".join(vals) + " |")

    report = "\n".join(lines) + "\n"
    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(report, encoding="utf-8")
        print(f"saved {args.out_md.name}")
    else:
        print(report)


def read_calib_ratings(path):
    ratings = {}
    texts = {}
    annotators = set()
    seen_ids = set()
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        label_cols = [c for c in fieldnames if c.startswith("label_")]
        if not label_cols:
            raise SystemExit(f"{path.name}: no label_* columns")
        col_pairs = []
        for col in label_cols:
            model_col = f"model_{col.split('_')[-1]}"
            if model_col not in fieldnames:
                raise SystemExit(f"{path.name}: missing {model_col}")
            col_pairs.append((col, model_col))
        for row in reader:
            sid = str(row["id"])
            if sid in seen_ids:
                raise SystemExit(f"{path.name}: duplicate id {sid}")
            seen_ids.add(sid)
            ann = row.get("annotator", "").strip()
            if ann:
                annotators.add(ann)
            for col, model_col in col_pairs:
                raw = row[col].strip()
                if not raw:
                    raise SystemExit(f"{path.name}: missing {col} for id {sid}")
                labels = sorted(parse_labels(raw, sid))
                ratings[(sid, col)] = ",".join(labels)
                texts[(sid, col)] = row[model_col].strip()
    if len(annotators) > 1:
        raise SystemExit(f"{path.name}: multiple annotators {sorted(annotators)}")
    rater_name = next(iter(annotators)) if annotators else path.stem
    return rater_name, ratings, texts


def cohen_kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum((ca[k] / n) * (cb[k] / n) for k in set(ca) | set(cb))
    return float("nan") if pe == 1.0 else (po - pe) / (1.0 - pe)


def fleiss_kappa(ratings_by_item, n_raters):
    n_items = len(ratings_by_item)
    cats = sorted({lbl for vals in ratings_by_item.values() for lbl in vals})
    p_cat = {c: 0.0 for c in cats}
    p_i_sum = 0.0

    for vals in ratings_by_item.values():
        counts = Counter(vals)
        for c, cnt in counts.items():
            p_cat[c] += cnt
        p_i_sum += (sum(cnt * cnt for cnt in counts.values()) - n_raters) / (n_raters * (n_raters - 1))

    p_bar = p_i_sum / n_items
    pe = sum((cnt / (n_items * n_raters)) ** 2 for cnt in p_cat.values())
    return float("nan") if pe == 1.0 else (p_bar - pe) / (1.0 - pe)


def fmt_kappa(val):
    return "undefined (pe=1)" if math.isnan(val) else f"{val:.4f}"


def cmd_kappa(args):
    if len(args.calib_csvs) < 2:
        raise SystemExit("need at least 2 calibration files")
    seen_paths = set()
    seen_raters = set()
    all_maps = []
    for p in args.calib_csvs:
        rp = p.resolve()
        if rp in seen_paths:
            raise SystemExit(f"duplicate calibration file: {p.name}")
        seen_paths.add(rp)
        rater_name, ratings, texts = read_calib_ratings(p)
        if rater_name in seen_raters:
            raise SystemExit(f"duplicate annotator '{rater_name}'")
        seen_raters.add(rater_name)
        all_maps.append((rater_name, ratings, texts))

    base_name, base_ratings, base_texts = all_maps[0]
    items = sorted(base_ratings.keys())
    for name, m, t in all_maps[1:]:
        if set(m.keys()) != set(items):
            raise SystemExit(f"{name}: items do not match {base_name}")
        for k in items:
            if t[k] != base_texts[k]:
                raise SystemExit(f"{name}: summary text for {k[0]} {k[1]} does not match {base_name}")

    by_item = {item: [m[item] for _, m, _ in all_maps] for item in items}
    fk = fleiss_kappa(by_item, len(all_maps))
    print(f"items={len(items)} raters={len(all_maps)} fleiss_kappa={fmt_kappa(fk)}")
    for i in range(len(all_maps)):
        for j in range(i + 1, len(all_maps)):
            na, ma, _ = all_maps[i]
            nb, mb, _ = all_maps[j]
            ck = cohen_kappa([ma[k] for k in items], [mb[k] for k in items])
            print(f"  cohen_kappa({na}, {nb}) = {fmt_kappa(ck)}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build")
    p_build.add_argument("--test", type=Path, default=SAMSUM_TEST)
    p_build.add_argument("--preds", nargs="+", required=True)
    p_build.add_argument("--n_main", type=int, default=100)
    p_build.add_argument("--n_calib", type=int, default=20)
    p_build.add_argument("--annotators", default="1,2,3,4")
    p_build.add_argument("--seed", type=int, default=42)
    p_build.add_argument("--out_dir", type=Path, required=True)
    p_build.add_argument("--key_out", type=Path, required=True)

    p_unblind = sub.add_parser("unblind")
    p_unblind.add_argument("--labeled_csv", type=Path, required=True)
    p_unblind.add_argument("--key", type=Path, required=True)
    p_unblind.add_argument("--out_md", type=Path, default=None)

    p_kappa = sub.add_parser("kappa")
    p_kappa.add_argument("--calib_csvs", nargs="+", type=Path, required=True)

    args = ap.parse_args()
    if args.cmd == "build":
        cmd_build(args)
    elif args.cmd == "unblind":
        cmd_unblind(args)
    else:
        cmd_kappa(args)


if __name__ == "__main__":
    main()
