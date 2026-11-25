import hashlib
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMSUM_DIR = REPO_ROOT / "sick" / "data" / "samsum"
SAMSUM_TEST = SAMSUM_DIR / "test.jsonl"


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def sha256_file(path):
    # Normalize CRLF to LF so hashes match across Windows and Linux.
    data = Path(path).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def load_pred_map(path):
    rows = read_jsonl(path)
    out = {}
    for idx, row in enumerate(rows, start=1):
        if "id" not in row or "summary" not in row:
            raise ValueError(f"{path} line {idx}: missing 'id' or 'summary'")
        sid = str(row["id"])
        if sid in out:
            raise ValueError(f"{path}: duplicate id {sid}")
        out[sid] = row["summary"].strip()
    return out
