# Build SICK inputs and SICK++ targets exactly like upstream data/dataset.py.
from __future__ import annotations

import glob
import json
import os
from collections import Counter
from typing import Dict, Iterable, List, Optional

SPLITS = ("train", "validation", "test")
RELATIONS = ("xIntent", "xWant", "xNeed", "xReason", "HinderedBy")
UPSTREAM_FIXED_TARGET_INDEX = 6054          # position in the original train.json ...
UPSTREAM_FIXED_TARGET_ID = "13828807"        # ... which is this id (empty dialogue)
UPSTREAM_FIXED_TARGET_TEXT = "problem with presentation."


# File locations (relative to the COMET_data folder downloaded from the
# authors' Google Drive). Paths copied from upstream dataset.py.
def expected_files(variant: str, selector: str, split: str) -> Dict[str, str]:
    # Relative paths of the commonsense json files for one split.
    if variant == "paracomet":
        files = {"dialogue": f"paracomet/dialogue/samsum/dialog_{split}_split5_collated.json"}
        if selector == "sbert":
            files["z"] = f"paracomet/dialogue/samsum/sentence_transformer/paracomet_{split}_z.json"
        if split == "train":
            files["summary"] = "paracomet/summary/samsum/summary_train_split5_collated.json"
            if selector == "sbert":
                files["w"] = "paracomet/summary/samsum/sentence_transformer/paracomet_train_w.json"
    elif variant == "comet":
        files = {"dialogue": f"comet/dialogue/samsum/comet_{split}.json"}
        if selector == "sbert":
            files["z"] = f"comet/dialogue/samsum/sentence_transformer/comet_{split}_z.json"
        if split == "train":
            files["summary"] = "comet/summary/samsum/comet_train_w.json"
            if selector == "sbert":
                files["w"] = "comet/summary/samsum/sentence_transformer/comet_train_w.json"
    else:
        raise ValueError(f"unknown variant {variant!r}")
    return files


def locate(comet_dir: str, rel_path: str) -> str:
    # Find rel_path under comet_dir (tolerates an extra top folder).
    exact = os.path.join(comet_dir, rel_path)
    if os.path.isfile(exact):
        return exact
    name = os.path.basename(rel_path)
    candidates = [h.replace("\\", "/") for h in
                  glob.glob(os.path.join(comet_dir, "**", name), recursive=True)]
    hits = [h for h in candidates if h.endswith("/" + rel_path)]
    if not hits:  # tolerate renamed top-level folders, but keep sub-folder order
        tail = "/".join(rel_path.split("/")[-3:])
        hits = [h for h in candidates if h.endswith("/" + tail)]
    if len(hits) == 1:
        return hits[0]
    if len(hits) > 1:
        raise FileNotFoundError(f"{rel_path}: several candidates {hits}")
    raise FileNotFoundError(f"{rel_path} not found under {comet_dir}")


def load_json(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# Upstream helpers
def process_media_msg(sentence: str, person: str, commonsense: str) -> str:
    # Copy of upstream SamsumDataset.process_media_msg.
    if ("<file_photo>" in sentence) or ("<photo_file>" in sentence) or ("<file_picture>" in sentence):
        return "<I> " + person + " sent a photo. </I>" + "\n"
    elif ("<video>" in sentence) or ("<file_video>" in sentence):
        return "<I> " + person + " sent a video. </I>" + "\n"
    elif "<file_gif>" in sentence:
        return "<I> " + person + " sent a file. </I>" + "\n"
    elif ("<file_other>" in sentence) or ("<file_others>" in sentence):
        return "<I> " + person + " sent a file. </I>" + "\n"
    elif ("<link>" in sentence) or ("<file_link>" in sentence):
        return "<I> " + person + " sent a link. </I>" + "\n"
    elif "<location>" in sentence:
        return "<I> " + person + " sent a location. </I>" + "\n"
    else:
        if commonsense.strip() != "none":
            return "<I> " + commonsense.strip() + ". </I>" + "\n"
        else:
            return ""


def _para_relation(relation: str) -> str:
    return relation if relation.startswith("<") else f"<|{relation}|>"


class SickInputBuilder:
    # Builds the encoder input and the SICK++ target.

    def __init__(self, comet_dir: str, variant: str = "paracomet", selector: str = "sbert",
                 relation: str = "xIntent", supervision_relation: str = "xIntent"):
        if selector not in ("sbert", "relation"):
            raise ValueError("selector must be 'sbert' or 'relation'")
        self.comet_dir = comet_dir
        self.variant = variant
        self.selector = selector
        self.relation = _para_relation(relation) if variant == "paracomet" else relation
        self.supervision_relation = (_para_relation(supervision_relation)
                                     if variant == "paracomet" else supervision_relation)
        self.stats: Counter = Counter()
        self._cache: Dict[str, Dict] = {}

    # files
    def load_split(self, split: str) -> Dict[str, Dict]:
        out = {}
        for key, rel in expected_files(self.variant, self.selector, split).items():
            if self.selector == "relation" and key in ("z", "w"):
                continue
            out[key] = load_json(locate(self.comet_dir, rel))
        self._cache[split] = out
        return out

    # input
    def build_input(self, split: str, dialog_id: str, raw_dialogue: str) -> str:
        files = self._cache[split]
        dia_all, z = files["dialogue"], files.get("z")
        try:
            if self.variant == "paracomet":
                dia = dia_all[dialog_id]
                dialogue = ""
                for sent_idx, sent in dia.items():
                    sentence = sent["sentence"].strip()
                    tokens = sentence.split()
                    if not tokens:  # upstream would crash with IndexError here
                        self.stats["empty_sentence"] += 1
                    person = tokens[0] if tokens else ""
                    if self.selector == "sbert":
                        commonsense = z[dialog_id][str(sent_idx)]["out"]
                    else:
                        commonsense = sent[self.relation][0].strip()
                    dialogue += sentence + "\n"
                    if sentence != commonsense:
                        dialogue += process_media_msg(sentence, person, commonsense)
            else:  # plain COMET
                dia = dia_all[dialog_id]
                dialogue = ""
                for sent_idx, sent in enumerate(dia):
                    person = sent["speaker"].replace(": ", "").replace(":", "").strip()
                    sentence = sent["sentence"].strip()
                    if self.selector == "sbert":
                        commonsense = z[dialog_id][str(sent_idx)]["out"]
                    else:
                        commonsense = sent[self.relation][0].strip()
                    commonsense = commonsense.replace("PersonX", "Person").replace("PersonY", "Person")
                    dialogue += person + " said \"" + sentence + ".\"" + "\n"
                    if sent["speaker"] + sentence != commonsense:
                        dialogue += process_media_msg(sentence, person, commonsense)
            self.stats[f"{split}_with_commonsense"] += 1
            return dialogue
        except KeyError:
            self.stats[f"{split}_keyerror_fallback_raw"] += 1
            return raw_dialogue

    # target
    def build_target(self, index: int, dialog_id: str) -> str:
        # SICK++ target: commonsense of the gold summary (train only).
        files = self._cache["train"]
        w, summ_all = files.get("w"), files.get("summary")
        try:
            if self.variant == "paracomet":
                if dialog_id == UPSTREAM_FIXED_TARGET_ID:
                    self.stats["train_target_fixed_13828807"] += 1
                    return UPSTREAM_FIXED_TARGET_TEXT
                text = ""
                if self.selector == "sbert":
                    for _, summ in w[dialog_id].items():
                        cs = summ["out"].strip().strip(".") + ". "
                        text += cs.replace("PersonX", "Person").replace("PersonY", "Person")
                else:
                    for _, summ in summ_all[dialog_id].items():
                        try:
                            text += summ[self.supervision_relation][0].strip() + ". "
                        except KeyError:
                            text = ""
                return text
            else:
                text = ""
                if self.selector == "sbert":
                    for _, summ in w[dialog_id].items():
                        cs = summ["out"].strip() + ". "
                        text += cs.replace("PersonX", "Person").replace("PersonY", "Person")
                else:
                    for summ in summ_all[dialog_id]:
                        cs = summ[self.supervision_relation][0].strip() + ". "
                        text += cs.replace("PersonX", "Person").replace("PersonY", "Person")
                return text
        except KeyError:
            # Upstream has no try/except here (it would crash); we keep going
            # with an empty target and report how often it happens.
            self.stats["train_target_missing"] += 1
            return ""


# jsonl helpers
def read_jsonl(path: str) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str, rows: Iterable[dict]) -> int:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def speakers_of(dialogue: str) -> List[str]:
    # Speaker names of a SAMSum dialogue.
    names: List[str] = []
    for line in dialogue.replace("\r\n", "\n").split("\n"):
        if ":" in line:
            name = line.split(":", 1)[0].strip()
            if name and len(name) <= 40 and name not in names:
                names.append(name)
    return names


def check_ids(ids: Iterable[str], table: Optional[dict]) -> int:
    if table is None:
        return 0
    return sum(1 for i in ids if i not in table)
