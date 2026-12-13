import argparse
import bisect
import json
import pickle
import subprocess
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

FIRST = {"i", "me", "my"}
SECOND = {"you", "u", "your"}
THIRD = {"he", "she", "him", "her", "it", "his"}

COREF_ANNOTATORS = "tokenize,ssplit,pos,lemma,ner,parse,coref"
OPENIE_ANNOTATORS = "tokenize,ssplit,pos,lemma,ner,depparse,natlog,openie"

# OpenIE TRIPLE: (S, V, O)

# Manager for coref using multi threads and OpenIE requests
class CoreNLPServer:
    def __init__(self, home, port, memory, threads):
        self.port = port
        self.cmd = [
            "java",
            f"-mx{memory}",
            "-cp",
            str(Path(home) / "*"),
            "edu.stanford.nlp.pipeline.StanfordCoreNLPServer",
            "-port",
            str(port),
            "-threads",
            str(threads),
            "-timeout",
            "300000",
        ]
        self.proc = None

    def __enter__(self):
        self.proc = subprocess.Popen(
            self.cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        for _ in range(300):
            if self.proc.poll() is not None:
                raise RuntimeError("CoreNLP server exited early")
            try:
                urllib.request.urlopen(f"http://localhost:{self.port}/ready", timeout=2)
                return self
            except OSError:
                time.sleep(1)
        self.proc.terminate()
        raise RuntimeError("CoreNLP server did not start")

    def __exit__(self, *exc):
        if self.proc is not None:
            self.proc.terminate()
            self.proc.wait()

    def annotate(self, text, annotators, timeout=300):
        props = json.dumps(
            {
                "annotators": annotators,
                "outputFormat": "json",
                "ssplit.newlineIsSentenceBreak": "always",
            }
        )
        url = f"http://localhost:{self.port}/?properties=" + urllib.parse.quote(props)
        request = urllib.request.Request(
            url,
            data=text.encode("utf-8"),
            headers={"Content-Type": "text/plain; charset=utf-8"},
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))


# Sync splitting with prepare_data.py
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


def read_conversations(data):
    convs = []
    for item in data:
        text = item["dialogue"].replace("|", " ")
        lines = text.split("\r\n")
        if len(lines) == 1:
            lines = text.split("\n")
        lines = [line.strip() for line in lines if line.strip()]
        if len(lines) == 1:
            continue
        convs.append(lines)
    return convs


def split_speaker(line):
    name, sep, sentence = line.partition(":")
    if not sep:
        return "Speaker", line
    return name.strip() or "Speaker", sentence.replace(":", "").strip()

# Merge consecutive spk turns of one speaker
def merge_turns(conv):
    turns = []
    for line in conv:
        name, sentence = split_speaker(line)
        if turns and turns[-1][0] == name:
            turns[-1][1] += " . " + sentence
        else:
            turns.append([name, sentence])
    return turns


def third_person_targets(data):
    targets = {}
    for mentions in data.get("corefs", {}).values():
        head = next((m for m in mentions if m.get("isRepresentativeMention")), None)
        if head is None or head.get("type") == "PRONOMINAL":
            continue
        for m in mentions:
            if m["text"].lower() in THIRD and m["endIndex"] - m["startIndex"] == 1:
                targets[(m["sentNum"], m["startIndex"])] = head["text"]
    return targets


# Convert pronouns used in dialogue into explicit names
def rewrite_turns(turns, server):
    text = "\n".join(t[1] for t in turns)
    if not text.strip():
        return []
    starts = []
    pos = 0
    for _, utt in turns:
        starts.append(pos)
        pos += len(utt) + 1

    data = server.annotate(text, COREF_ANNOTATORS)
    targets = third_person_targets(data)

    words = [[] for _ in turns]
    for sent_idx, sent in enumerate(data.get("sentences", []), start=1):
        for tok in sent.get("tokens", []):
            k = bisect.bisect_right(starts, tok["characterOffsetBegin"]) - 1
            k = max(0, min(len(turns) - 1, k))
            low = tok["originalText"].lower()
            if low in FIRST:
                word = turns[k][0]
            elif low in SECOND:
                word = turns[k + 1][0] if k + 1 < len(turns) else turns[k - 1][0]
            elif low in THIRD and (sent_idx, tok["index"]) in targets:
                word = targets[(sent_idx, tok["index"])]
            else:
                word = tok["originalText"]
            words[k].append(word)
    return [" ".join(w) + " ." for w in words if w]


def compress_triple(triples):
    merged = []
    for cur in triples:
        subj = cur["subject"].strip()
        rel = cur["relation"].strip()
        obj = cur["object"].strip()
        if not subj or not rel or not obj:
            continue
        matched = False
        for item in merged:
            if item[0] == subj and item[1] == rel:
                if len(obj) > len(item[2]):
                    item[2] = obj
                matched = True
            elif item[0] == subj and item[2] == obj:
                if len(rel) > len(item[1]):
                    item[1] = rel
                matched = True
            elif item[2] == obj and item[1] == rel:
                if len(subj) > len(item[0]):
                    item[0] = subj
                matched = True
        if not matched:
            merged.append([subj, rel, obj])
    return merged


def triples_for(conv, server, retries):
    last_err = None
    for attempt in range(retries + 1):
        try:
            texts = rewrite_turns(merge_turns(conv), server)
            if not texts:
                return []
            data = server.annotate("\n".join(texts), OPENIE_ANNOTATORS)
            triples = []
            for sent in data.get("sentences", []):
                if any(tok["word"] == "?" for tok in sent.get("tokens", [])):
                    continue
                found = sent.get("openie", [])
                if found:
                    triples.extend(compress_triple(found))
            return triples
        except Exception as err:
            last_err = err
            if attempt < retries:
                time.sleep(1.5)
    raise last_err


def run_triples(args):
    from tqdm import tqdm

    rows = load_split_rows(Path(args.in_dir), args.split)
    all_convs = read_conversations(rows)
    end_idx = len(all_convs) if args.end is None else min(args.end, len(all_convs))
    convs = all_convs[args.start:end_idx]

    results = [None] * len(convs)
    failed = 0
    with CoreNLPServer(args.corenlp_dir, args.port, args.memory, args.workers) as server:
        def worker(pair):
            local_idx, conv = pair
            try:
                return local_idx, triples_for(conv, server, args.retries), None
            except Exception as err:
                return local_idx, [], str(err)

        indexed = list(enumerate(convs))
        if args.workers <= 1:
            for pair in tqdm(indexed):
                local_idx, res, err = worker(pair)
                results[local_idx] = res
                if err is not None:
                    failed += 1
                    print("failed", args.start + local_idx, err)
        else:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                for local_idx, res, err in tqdm(pool.map(worker, indexed), total=len(indexed)):
                    results[local_idx] = res
                    if err is not None:
                        failed += 1
                        print("failed", args.start + local_idx, err)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.split}_triples_{args.start:05d}.pkl"
    with out_path.open("wb") as f:
        pickle.dump(results, f, protocol=4)
    avg_triples = sum(len(item) for item in results) / max(1, len(results))
    print(f"saved {out_path.name} count={len(results)} avg_triples={avg_triples:.2f} failed={failed}")


def sanitize_node(text):
    return text.replace("<s>", " ").replace("</s>", " ").replace("\n", " ").strip()


def build_graph(triples, size, max_nodes):
    adj = [[0] * size for _ in range(size)]
    node_id = {}
    nodes = []
    for triple in triples:
        cleaned = [sanitize_node(part) for part in triple]
        if any(not part for part in cleaned):
            continue
        new_nodes = [part for part in cleaned if part not in node_id]
        if len(nodes) + len(set(new_nodes)) > max_nodes:
            continue
        for part in cleaned:
            if part not in node_id:
                node_id[part] = len(node_id)
                nodes.append(part)
        subj_id = node_id[cleaned[0]]
        rel_id = node_id[cleaned[1]]
        obj_id = node_id[cleaned[2]]
        adj[subj_id][subj_id] = 1
        adj[rel_id][rel_id] = 1
        adj[obj_id][obj_id] = 1
        adj[subj_id][rel_id] = 1
        adj[rel_id][subj_id] = 1
        adj[rel_id][obj_id] = 1
        adj[obj_id][rel_id] = 1

    if not nodes:
        adj[0][0] = 1
        return "<pad>", adj
    return ". </s><s> ".join(nodes), adj


# Merge triples into pickle (.pkl) files for training
def run_graphs(args):
    out_dir = Path(args.out_dir)
    shard_paths = sorted(out_dir.glob(f"{args.split}_triples_*.pkl"))
    if not shard_paths:
        raise FileNotFoundError(f"No {args.split}_triples_*.pkl files found in {out_dir}")
    triples = []
    for path in shard_paths:
        with path.open("rb") as f:
            triples.extend(pickle.load(f))

    raw_max = max((len({sanitize_node(n) for t in item for n in t if sanitize_node(n)}) for item in triples), default=1)
    size = max(1, min(raw_max, args.max_nodes))
    pairs = [build_graph(item, size, args.max_nodes) for item in triples]

    actions_list = [pair[0] for pair in pairs]
    adj_list = [pair[1] for pair in pairs]
    with (out_dir / f"{args.split}_actions.pkl").open("wb") as f:
        pickle.dump(actions_list, f, protocol=4)
    with (out_dir / f"{args.split}_action_adj.pkl").open("wb") as f:
        pickle.dump(adj_list, f, protocol=4)

    empty_count = sum(1 for text in actions_list if text == "<pad>")
    avg_triples = sum(len(item) for item in triples) / max(1, len(triples))
    print(
        f"split={args.split} count={len(triples)} avg_triples={avg_triples:.2f} "
        f"empty={empty_count} raw_max_nodes={raw_max} matrix_size={size}"
    )


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    triples_cmd = sub.add_parser("triples")
    triples_cmd.add_argument("--split", required=True)
    triples_cmd.add_argument("--in_dir", default="corpus")
    triples_cmd.add_argument("--out_dir", default="sbart/data/graph")
    triples_cmd.add_argument("--corenlp_dir", default="corenlp")
    triples_cmd.add_argument("--port", type=int, default=9000)
    triples_cmd.add_argument("--memory", default="4g")
    triples_cmd.add_argument("--workers", type=int, default=4)
    triples_cmd.add_argument("--retries", type=int, default=2)
    triples_cmd.add_argument("--start", type=int, default=0)
    triples_cmd.add_argument("--end", type=int, default=None)
    triples_cmd.set_defaults(func=run_triples)

    graphs_cmd = sub.add_parser("graphs")
    graphs_cmd.add_argument("--split", required=True)
    graphs_cmd.add_argument("--out_dir", default="sbart/data/graph")
    graphs_cmd.add_argument("--max_nodes", type=int, default=72)
    graphs_cmd.set_defaults(func=run_graphs)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
