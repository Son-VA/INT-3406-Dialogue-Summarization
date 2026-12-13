import argparse
import bisect
import json
import pickle
import subprocess
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from tqdm import tqdm

FIRST = ["i", "me", "my"]
SECOND = ["you", "u", "your"]
THIRD = ["he", "she", "him", "her", "it", "his"]

COREF_ANNOTATORS = "tokenize,ssplit,pos,lemma,ner,parse,coref"
OPENIE_ANNOTATORS = "tokenize,ssplit,pos,lemma,ner,depparse,natlog,openie"


class CoreNLPServer:
    def __init__(self, home, port, memory):
        self.port = port
        self.cmd = [
            "java",
            f"-mx{memory}",
            "-cp",
            str(Path(home) / "*"),
            "edu.stanford.nlp.pipeline.StanfordCoreNLPServer",
            "-port",
            str(port),
            "-timeout",
            "300000",
        ]

    def __enter__(self):
        self.proc = subprocess.Popen(self.cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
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
        self.proc.terminate()
        self.proc.wait()

    def annotate(self, text, annotators):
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
            data=text.encode("utf8"),
            headers={"Content-Type": "text/plain; charset=utf-8"},
        )
        with urllib.request.urlopen(request, timeout=600) as response:
            return json.loads(response.read().decode("utf8"))


def read_conversations(data):
    convs = []
    for item in data:
        text = item["dialogue"].replace("|", " ")
        lines = text.split("\r\n")
        if len(lines) == 1:
            lines = text.split("\n")
        if len(lines) == 1:
            continue
        convs.append(lines)
    return convs


def split_speaker(line):
    name, _, sentence = line.partition(":")
    return name, sentence.replace(":", "")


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
        head = next((m for m in mentions if m["isRepresentativeMention"]), None)
        if head is None or head["type"] == "PRONOMINAL":
            continue
        for m in mentions:
            if m["text"].lower() in THIRD and m["endIndex"] - m["startIndex"] == 1:
                targets[(m["sentNum"], m["startIndex"])] = head["text"]
    return targets


def rewrite_turns(turns, server):
    text = "\n".join(t[1] for t in turns)
    starts, pos = [], 0
    for _, utt in turns:
        starts.append(pos)
        pos += len(utt) + 1

    data = server.annotate(text, COREF_ANNOTATORS)
    targets = third_person_targets(data)

    words = [[] for _ in turns]
    for s, sent in enumerate(data["sentences"], start=1):
        for tok in sent["tokens"]:
            k = bisect.bisect_right(starts, tok["characterOffsetBegin"]) - 1
            low = tok["originalText"].lower()
            if low in FIRST:
                word = turns[k][0]
            elif low in SECOND:
                word = turns[k + 1][0] if k + 1 < len(turns) else turns[k - 1][0]
            elif low in THIRD and (s, tok["index"]) in targets:
                word = targets[(s, tok["index"])]
            else:
                word = tok["originalText"]
            words[k].append(word)
    return [" ".join(w) + " ." for w in words]


def compress_triple(triples):
    merged = []
    for cur in triples:
        subj, rel, obj = cur["subject"], cur["relation"], cur["object"]
        matched = False
        for m in merged:
            if m[0] == subj and m[1] == rel:
                if len(obj) > len(m[2]):
                    m[2] = obj
                matched = True
            elif m[0] == subj and m[2] == obj:
                if len(rel) > len(m[1]):
                    m[1] = rel
                matched = True
            elif m[2] == obj and m[1] == rel:
                if len(subj) > len(m[0]):
                    m[0] = subj
                matched = True
        if not matched:
            merged.append([subj, rel, obj])
    return merged


def triples_for(conv, server):
    texts = rewrite_turns(merge_turns(conv), server)
    data = server.annotate("\n".join(texts), OPENIE_ANNOTATORS)
    triples = []
    for sent in data["sentences"]:
        if any(tok["word"] == "?" for tok in sent["tokens"]):
            continue
        found = sent.get("openie", [])
        if found:
            triples.extend(compress_triple(found))
    return triples


def run_triples(args):
    with open(Path(args.in_dir) / f"{args.split}.json", encoding="utf8") as f:
        convs = read_conversations(json.load(f))[args.start:args.end]
    results = []
    with CoreNLPServer(args.corenlp_dir, args.port, args.memory) as server:
        for i, conv in enumerate(tqdm(convs), start=args.start):
            try:
                results.append(triples_for(conv, server))
            except Exception as err:
                print("failed", i, err)
                results.append([])
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{args.split}_triples_{args.start:05d}.pkl", "wb") as f:
        pickle.dump(results, f)


def build_graph(triples, size):
    adj = np.zeros([size, size])
    if not triples:
        return "<pad>", adj
    node_id = {}
    nodes = []
    for triple in triples:
        for node in triple:
            if node not in node_id:
                node_id[node] = len(node_id)
                nodes.append(node)
        s, r, o = [node_id[n] for n in triple]
        for i in (s, r, o):
            adj[i][i] = 1
        adj[s][r] = adj[r][s] = 1
        adj[r][o] = adj[o][r] = 1
    return ". </s><s> ".join(nodes), adj


def run_graphs(args):
    out_dir = Path(args.out_dir)
    triples = []
    for path in sorted(out_dir.glob(f"{args.split}_triples_*.pkl")):
        with open(path, "rb") as f:
            triples.extend(pickle.load(f))
    size = max(len({n for t in item for n in t}) for item in triples)
    pairs = [build_graph(item, size) for item in triples]
    with open(out_dir / f"{args.split}_actions.pkl", "wb") as f:
        pickle.dump([p[0] for p in pairs], f)
    with open(out_dir / f"{args.split}_action_adj.pkl", "wb") as f:
        pickle.dump([p[1] for p in pairs], f)
    print(args.split, len(triples), size)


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
    triples_cmd.add_argument("--start", type=int, default=0)
    triples_cmd.add_argument("--end", type=int, default=None)
    triples_cmd.set_defaults(func=run_triples)

    graphs_cmd = sub.add_parser("graphs")
    graphs_cmd.add_argument("--split", required=True)
    graphs_cmd.add_argument("--out_dir", default="sbart/data/graph")
    graphs_cmd.set_defaults(func=run_graphs)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()