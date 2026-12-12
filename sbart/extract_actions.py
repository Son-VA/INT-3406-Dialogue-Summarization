import argparse
import json
import pickle
import re
from pathlib import Path

import neuralcoref
import numpy as np
import spacy
from nltk.tokenize import word_tokenize
from openie import StanfordOpenIE
from tqdm import tqdm

nlp = spacy.load("en")
neuralcoref.add_to_pipe(nlp)

FIRST = ["i", "me", "my"]
SECOND = ["you", "u", "your"]
THIRD = ["he", "she", "him", "her", "it", "his"]

ALPHABETS = r"([A-Za-z])"
PREFIXES = r"(Mr|St|Mrs|Ms|Dr|Prof|Capt|Cpt|Lt|Mt)[.]"
SUFFIXES = r"(Inc|Ltd|Jr|Sr|Co)"
STARTERS = r"(Mr|Mrs|Ms|Dr|He\s|She\s|It\s|They\s|Their\s|Our\s|We\s|But\s|However\s|That\s|This\s|Wherever)"
ACRONYMS = r"([A-Z][.][A-Z][.](?:[A-Z][.])?)"
WEBSITES = r"[.](com|net|org|io|gov|me|edu)"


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

# Format into the form: "Speaker: Say sth"
def split_speaker(line):
    name, _, sentence = line.partition(":")
    return name, sentence.replace(":", "")


# Merge consecutive speaking turns of one person
def merge_turns(conv):
    turns = []
    for line in conv:
        name, sentence = split_speaker(line)
        if turns and turns[-1][0] == name:
            turns[-1][1] += " . " + sentence
        else:
            turns.append([name, sentence])
    return turns


# Use neuralcoref to return coreference of a person/object
def coref_clusters(text):
    return nlp(text)._.coref_clusters


def find_nearest_coref(conv, index, word):
    context = ""
    for i in range(index, -1, -1):
        context = conv[i][1] + " " + context
        for cluster in coref_clusters(context):
            main = str(cluster.main)
            if word in [str(m) for m in cluster.mentions] and main.lower() not in THIRD:
                return main
    return word


# Rewrite pronouns into speaker names from third person perspective
def transform_perspective(conv):
    out = []
    for i, (name, utt) in enumerate(conv):
        words = []
        for word in word_tokenize(utt):
            low = word.lower()
            if low in FIRST:
                words.append(name)
            elif low in SECOND:
                try:
                    words.append(conv[i + 1][0])
                except IndexError:
                    words.append(conv[i - 1][0])
            elif low in THIRD:
                words.append(find_nearest_coref(conv, i, word))
            else:
                words.append(word)
        out.append(" ".join(words) + " .")
    return out

# Split a paragraph into sentences, preserving abbr, decimals, acronyms
def sentence_tokenize(text):
    text = " " + text + "  "
    text = text.replace("\n", " ")
    text = re.sub(PREFIXES, "\\1<prd>", text)
    text = re.sub(WEBSITES, "<prd>\\1", text)
    if "Ph.D" in text:
        text = text.replace("Ph.D.", "Ph<prd>D<prd>")
    text = re.sub(r"\s" + ALPHABETS + "[.] ", " \\1<prd> ", text)
    text = re.sub(ACRONYMS + " " + STARTERS, "\\1<stop> \\2", text)
    text = re.sub(ALPHABETS + "[.]" + ALPHABETS + "[.]" + ALPHABETS + "[.]", "\\1<prd>\\2<prd>\\3<prd>", text)
    text = re.sub(ALPHABETS + "[.]" + ALPHABETS + "[.]", "\\1<prd>\\2<prd>", text)
    text = re.sub(" " + SUFFIXES + "[.] " + STARTERS, " \\1<stop> \\2", text)
    text = re.sub(" " + SUFFIXES + "[.]", " \\1<prd>", text)
    text = re.sub(" " + ALPHABETS + "[.]", " \\1<prd>", text)
    text = re.sub("([0-9])[.]([0-9])", "\\1<prd>\\2", text)
    if "..." in text:
        text = text.replace("...", "<prd><prd><prd>")
    if "”" in text:
        text = text.replace(".”", "”.")
    if '"' in text:
        text = text.replace('."', '".')
    if "!" in text:
        text = text.replace('!"', '"!')
    if "?" in text:
        text = text.replace('?"', '"?')
    text = text.replace(".", ".<stop>")
    text = text.replace("?", "?<stop>")
    text = text.replace("!", "!<stop>")
    text = text.replace("<prd>", ".")
    sentences = text.split("<stop>")[:-1]
    return [s.strip() for s in sentences]

# TRIPLE: (S, V, O) of a sentence.
# Merge triples created by OpenIE that shares 2 parts, keeping the longer third part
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


def triples_for(conv, client):
    triples = []
    for utt in transform_perspective(merge_turns(conv)):
        for sent in sentence_tokenize(utt):
            if "?" in sent:
                continue
            found = client.annotate(sent)
            if found:
                triples.extend(compress_triple(found))
    return triples


# Extracts triple for a slice of one split and saves them as a chunk file
def run_triples(args):
    with open(Path(args.in_dir) / f"{args.split}.json", encoding="utf8") as f:
        convs = read_conversations(json.load(f))[args.start:args.end]
    results = []
    with StanfordOpenIE() as client:
        for conv in tqdm(convs):
            results.append(triples_for(conv, client))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{args.split}_triples_{args.start:05d}.pkl", "wb") as f:
        pickle.dump(results, f)

# Turn triples into node text and a symmetric adj matrix padded to fixed size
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


# Merge chunk files of a split and writes the action text and adjacency files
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