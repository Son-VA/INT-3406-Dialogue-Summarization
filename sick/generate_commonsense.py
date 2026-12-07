# Tạo lại tri thức thường thức cho SAMSum với COMET-ATOMIC 2020 (BART) và SBERT, dùng cho SICK và SICK++.
import argparse
import json
import os
import re
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sick_lib.common import SAMSUM_DIR, environment_info, save_json, short_path, split_sentences
from sick_lib.data import read_jsonl

# 5 quan hệ của COMET-ATOMIC 2020 được dùng trong SICK++.
RELATIONS = ["HinderedBy", "xWant", "xIntent", "xNeed", "xReason"]

TURN = re.compile(r"^\s*([^:\n]{1,40}):\s?(.*)$")

# Tách hội thoại thành danh sách lượt nói.
def split_turns(dialogue):
    turns = []
    for line in dialogue.replace("\r\n", "\n").split("\n"):
        if not line.strip():
            continue
        m = TURN.match(line)
        if m:
            turns.append([m.group(1).strip() + ":", m.group(2).strip()])
        elif turns:
            turns[-1][1] = (turns[-1][1] + " " + line.strip()).strip()
        else:
            turns.append(["", line.strip()])
    return [tuple(t) for t in turns]


def query(head, rel):
    return f"{head} {rel} [GEN]"

# Mô hình COMET-ATOMIC 2020 (BART) - các tham số lấy từ config paper.
class Comet:
    def __init__(self, path, device, fp16, num_beams):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(path)
        dtype = torch.float16 if fp16 and device == "cuda" else torch.float32
        self.model = AutoModelForSeq2SeqLM.from_pretrained(path, torch_dtype=dtype).to(device).eval()
        params = (self.model.config.task_specific_params or {}).get("summarization", {})
        self.gen = {k: v for k, v in params.items() if k in ("max_length", "min_length", "length_penalty",
                                                              "no_repeat_ngram_size", "early_stopping")}
        self.gen.update(num_beams=num_beams, num_return_sequences=num_beams)
        self.device, self.k = device, num_beams

    @torch.no_grad()
    def __call__(self, queries):
        enc = self.tok(queries, return_tensors="pt", padding=True, truncation=True, max_length=128).to(self.device)
        out = self.model.generate(**enc, **self.gen)
        dec = self.tok.batch_decode(out, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        return [[d.strip() for d in dec[i * self.k:(i + 1) * self.k]] for i in range(len(queries))]

# Biến câu thành vector theo cách của Sentence-BERT.
class Sbert:
    
    def __init__(self, name, device):
        from transformers import AutoModel, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).to(device).eval()
        self.device = device

    @torch.no_grad()
    def encode(self, texts, batch_size=256):
        out = []
        for s in range(0, len(texts), batch_size):
            enc = self.tok(texts[s:s + batch_size], padding=True, truncation=True, max_length=128,
                           return_tensors="pt").to(self.device)
            h = self.model(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).float()
            e = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
            out.append(torch.nn.functional.normalize(e, dim=-1).float().cpu())
        return torch.cat(out) if out else torch.zeros(0, 1)


def load_cache(path):
    cache = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                    cache[r["q"]] = r["out"]
                except (json.JSONDecodeError, KeyError):
                    pass
    return cache


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samsum", default=SAMSUM_DIR, help="SAMSum jsonl folder (default: data/samsum in the repo)")
    ap.add_argument("--comet_model", required=True, help="folder of the unzipped comet-atomic_2020_BART")
    ap.add_argument("--out", default="data/COMET_data")
    ap.add_argument("--splits", default="train,validation,test")
    ap.add_argument("--train_limit", type=int, default=None,
                    help="only the first N train dialogues (subset run); validation and test stay complete")
    ap.add_argument("--no_summary", action="store_true", help="skip train summaries (SICK only, no SICK++)")
    ap.add_argument("--batch_size", type=int, default=64, help="queries per generate() call")
    ap.add_argument("--num_beams", type=int, default=5)
    ap.add_argument("--sbert_model", default="sentence-transformers/all-mpnet-base-v2")
    ap.add_argument("--fp16", action="store_true", help="half precision on GPU")
    ap.add_argument("--max_hours", type=float, default=None,
                    help="stop COMET generation after this many hours, keep the cache, exit with code 3 "
                         "(Kaggle: a commit over 12 h loses its output). Re-run to continue.")
    ap.add_argument("--resume_cache", default=None, help="_query_cache.jsonl of an earlier, unfinished run")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    data = {}
    for split in splits:
        rows = read_jsonl(os.path.join(args.samsum, f"{split}.jsonl"))
        data[split] = rows[: args.train_limit] if (args.train_limit and split == "train") else rows

    # Gom câu cần sinh tri thức (lượt nói mọi split, tóm tắt train), bỏ trùng và xếp theo độ dài.
    turns = {s: {r["id"]: split_turns(r["dialogue"]) for r in rows} for s, rows in data.items()}
    summ_sents = {}
    if "train" in data and not args.no_summary:
        summ_sents = {r["id"]: [x for x in split_sentences(r["summary"].replace("\r\n", " ").strip()) if x.strip()]
                      for r in data["train"]}
    heads = set()
    for per_split in turns.values():
        for tlist in per_split.values():
            heads.update(f"{spk} {txt}".strip() for spk, txt in tlist)
    for sents in summ_sents.values():
        heads.update(sents)
    queries = sorted({query(h, rel) for h in heads for rel in RELATIONS}, key=len)

    # Chạy COMET và ghi lại kết quả.
    os.makedirs(args.out, exist_ok=True)
    cache_path = os.path.join(args.out, "_query_cache.jsonl")
    cache = load_cache(cache_path)
    if args.resume_cache and os.path.abspath(args.resume_cache) != os.path.abspath(cache_path):
        old = load_cache(args.resume_cache)
        new = {q: o for q, o in old.items() if q not in cache}
        with open(cache_path, "a", encoding="utf-8") as fc:
            for q, o in new.items():
                fc.write(json.dumps({"q": q, "out": o}, ensure_ascii=False) + "\n")
        cache.update(new)
        print(f"resumed {len(new)} cached queries", flush=True)
    todo = [q for q in queries if q not in cache]
    print(f"device={device} heads={len(heads)} queries={len(queries)} cached={len(queries) - len(todo)}", flush=True)
    t0 = time.time()
    if todo:
        comet = Comet(args.comet_model, device, args.fp16, args.num_beams)
        print("COMET generation kwargs:", comet.gen, flush=True)
        with open(cache_path, "a", encoding="utf-8") as fc:
            for s in range(0, len(todo), args.batch_size):
                batch = todo[s:s + args.batch_size]
                for q, outs in zip(batch, comet(batch)):
                    cache[q] = outs
                    fc.write(json.dumps({"q": q, "out": outs}, ensure_ascii=False) + "\n")
                fc.flush()
                done = s + len(batch)
                if done % (args.batch_size * 50) < args.batch_size or done == len(todo):
                    el = time.time() - t0
                    print(f"  {done}/{len(todo)} queries, {el / 60:.1f} min, "
                          f"~{el / done * (len(todo) - done) / 3600:.2f} h left", flush=True)
                if args.max_hours and time.time() - t0 > args.max_hours * 3600 and done < len(todo):
                    print(f"TIME BUDGET: stopped after {done}/{len(todo)} queries; cache kept. "
                          "Run again with --resume_cache to finish.", flush=True)
                    sys.exit(3)
        del comet
        if device == "cuda":
            torch.cuda.empty_cache()
    comet_seconds = time.time() - t0

    # Chọn suy luận bằng SBERT.
    t1 = time.time()
    sbert = Sbert(args.sbert_model, device)
    texts = sorted(heads | {c for q in queries for c in cache[q]})
    emb = sbert.encode(texts)
    index = {t: k for k, t in enumerate(texts)}

    def entry(head):
        cs = {rel: cache[query(head, rel)] for rel in RELATIONS}
        cands = [(rel, c) for rel in RELATIONS for c in cs[rel]]
        sims = emb[[index[c] for _, c in cands]] @ emb[index[head]]
        k = int(torch.argmax(sims))
        return cs, {"out": cands[k][1], "relation": cands[k][0], "score": round(float(sims[k]), 4)}

    # Ghi kết quả.
    base = os.path.join(args.out, "comet")
    stats, example = {}, None
    for split, per_split in turns.items():
        dia, z = {}, {}
        for did, tlist in per_split.items():
            dia[did], z[did] = [], {}
            for k, (spk, txt) in enumerate(tlist):
                cs, best = entry(f"{spk} {txt}".strip())
                dia[did].append({"speaker": spk, "sentence": txt, **cs})
                z[did][str(k)] = best
            if example is None and tlist:
                example = {"id": did, "turns": [f"{a} {b}" for a, b in tlist][:4],
                           "selected": [z[did][str(k)] for k in range(min(4, len(tlist)))]}
        save_json(os.path.join(base, "dialogue", "samsum", f"comet_{split}.json"), dia)
        save_json(os.path.join(base, "dialogue", "samsum", "sentence_transformer", f"comet_{split}_z.json"), z)
        rel_counts = {r: sum(1 for d in z.values() for v in d.values() if v["relation"] == r) for r in RELATIONS}
        stats[split] = {"dialogues": len(dia), "utterances": sum(map(len, dia.values())),
                        "selected_relation_counts": rel_counts,
                        "selected_none": sum(1 for d in z.values() for v in d.values() if v["out"] == "none")}

    if summ_sents:
        summ, w = {}, {}
        for did, sents in summ_sents.items():
            summ[did], w[did] = [], {}
            for k, sent in enumerate(sents):
                cs, best = entry(sent)
                summ[did].append({"sentence": sent, **cs})
                w[did][str(k)] = best
        save_json(os.path.join(base, "summary", "samsum", "comet_train_w.json"), summ)
        save_json(os.path.join(base, "summary", "samsum", "sentence_transformer", "comet_train_w.json"), w)
        stats["train_summaries"] = {"dialogues": len(summ), "sentences": sum(map(len, summ.values()))}

    info = {"comet_model": short_path(args.comet_model), "query_format": "<speaker>: <utterance> <rel> [GEN]",
            "relations": RELATIONS, "num_beams": args.num_beams, "num_return_sequences": args.num_beams,
            "sbert_model": short_path(args.sbert_model), "train_limit": args.train_limit, "splits": splits, "fp16": args.fp16,
            "n_queries": len(queries), "comet_seconds_this_run": round(comet_seconds, 1),
            "sbert_seconds": round(time.time() - t1, 1), "stats": stats, "environment": environment_info()}
    save_json(os.path.join(args.out, "generation_info.json"), info)
    print(json.dumps({k: info[k] for k in ("n_queries", "comet_seconds_this_run", "sbert_seconds", "stats")},
                     indent=1, ensure_ascii=False))
    print("example:", json.dumps(example, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
