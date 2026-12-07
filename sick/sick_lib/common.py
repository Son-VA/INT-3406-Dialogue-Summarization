# Các hàm dùng chung cho các scripts trong sick.
import hashlib
import json
import os
import random
import sys
import nltk
import numpy as np

# Dữ liệu SAMSum.
SICK_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMSUM_DIR = os.path.join(SICK_DIR, "data", "samsum")
SAMSUM_TEST = os.path.join(SAMSUM_DIR, "test.jsonl")

# Cố định seed cho random, numpy và torch để các lần chạy cho kết quả giống nhau.
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass

# Ghi kết quả ra file .json, tạo thư mục cha nếu chưa có.
def save_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)

# Kiểm tra các file dữ liệu có cùng nội dung không bằng mã băm SHA-256.
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def short_path(value):
    if isinstance(value, str) and os.path.isabs(value):
        return os.path.basename(os.path.normpath(value))
    return value

# Ghi lại các phiên bản python, các thư viện chính và GPU để đưa vào nhật kí chạy.
def environment_info():
    info = {"python": sys.version.split()[0]}
    for mod in ("torch", "transformers", "accelerate", "rouge_score", "bert_score", "nltk"):
        try:
            info[mod] = getattr(__import__(mod), "__version__", None)
        except ImportError:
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
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        return round(torch.cuda.max_memory_allocated(torch.cuda.current_device()) / 1024 ** 3, 2)
    except ImportError:
        return None

# Tách đoạn văn thành danh sách các câu.
def split_sentences(text):
    try:
        return nltk.sent_tokenize(text)
    except LookupError:
        nltk.download("punkt_tab", quiet=True)
        return nltk.sent_tokenize(text)

# Đặt mỗi câu trên 1 dòng.
def sent_newlines(text):
    return "\n".join(split_sentences(text.strip()))
