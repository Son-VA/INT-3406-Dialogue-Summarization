# Shared helpers: paths, seed, json, GPU memory, sentence splitting.
from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import re
import sys
import time

import numpy as np

# Reports contain Vietnamese text; a Windows console or a redirected stdout defaults to cp1252.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

# SAMSum shipped with the repo: original corpus.7z from the SAMSum authors
# (https://arxiv.org/src/1911.12237v2/anc/corpus.7z), 14,732 / 818 / 819 dialogues,
# texts unchanged, one jsonl per split with id, dialogue, summary. See data/samsum/samsum_info.json.
SICK_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMSUM_DIR = os.path.join(SICK_DIR, "data", "samsum")
SAMSUM_TEST = os.path.join(SAMSUM_DIR, "test.jsonl")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def save_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def environment_info() -> dict:
    info = {"python": sys.version.split()[0], "platform": platform.platform()}
    for mod in ("torch", "transformers", "accelerate", "datasets", "rouge_score", "bert_score", "nltk"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001 - optional packages
            info[mod] = None
    try:
        import torch
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
            info["cuda"] = torch.version.cuda
    except ImportError:
        pass
    return info


def gpu_peak_memory_gb():
    # Peak GPU memory of this process in GB (None without CUDA).
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        return round(torch.cuda.max_memory_allocated(torch.cuda.current_device()) / 1024 ** 3, 2)
    except ImportError:
        return None


class Timer:
    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self.start


# Sentence splitting used before ROUGE-Lsum (upstream: nltk.sent_tokenize)
_SPLITTER = None


def get_sentence_splitter():
    global _SPLITTER
    if _SPLITTER is not None:
        return _SPLITTER
    try:
        import nltk
        for res in ("punkt", "punkt_tab"):
            try:
                nltk.data.find(f"tokenizers/{res}")
            except LookupError:
                try:
                    nltk.download(res, quiet=True)
                except Exception:  # noqa: BLE001
                    pass
        nltk.sent_tokenize("Test. Test two.")
        _SPLITTER = nltk.sent_tokenize
    except Exception:  # noqa: BLE001
        print("[warn] nltk punkt unavailable: using a regex sentence splitter. "
              "ROUGE-Lsum may differ slightly from upstream.", file=sys.stderr)
        _SPLITTER = lambda t: [s for s in re.split(r"(?<=[.!?])\s+", t) if s]  # noqa: E731
    return _SPLITTER


def sent_newlines(text: str) -> str:
    # One sentence per line, as upstream does before ROUGE-Lsum.
    return "\n".join(get_sentence_splitter()(text.strip()))
