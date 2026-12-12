"""Read hashed raw byte splits, preserving every source file boundary."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np

T = 128


def sha(buf: bytes) -> str:
    return hashlib.sha256(buf).hexdigest()


def arrays(task: str, split: str) -> tuple[np.ndarray, np.ndarray]:
    if task not in ("text", "code") or split not in ("train", "val", "test"):
        raise ValueError("unknown task or split")
    root = Path(os.environ["HONE_DATA"])
    meta = json.loads((root / "splits.json").read_text())
    name = f"{task}-{split}"
    raw = (root / name).read_bytes()
    if sha(raw) != meta[name]["sha256"]:
        raise ValueError(f"invalid digest for {name}")
    sizes = [len(raw)]
    if task == "code":
        sizes = []
        offset = 0
        for record in meta["files"]:
            if record["split"] == split:
                size = record["size"]
                if size <= 0 or sha(raw[offset : offset + size]) != record["sha256"]:
                    raise ValueError(f"invalid code file at byte {offset}")
                sizes.append(size)
                offset += size
        if offset != len(raw):
            raise ValueError("code file lengths disagree with split size")
    starts = []
    offset = 0
    for size in sizes:
        # Each context predicts T targets and needs T + 1 consecutive bytes.
        if size > T:
            stride = 1 if split == "train" else T
            starts.append(np.arange(offset, offset + size - T, stride, dtype=np.int32))
        offset += size
    if not starts:
        raise ValueError("no complete windows")
    return np.frombuffer(raw, dtype=np.uint8), np.concatenate(starts)


def blocks(task: str, split: str) -> np.ndarray:
    data, starts = arrays(task, split)
    return data[starts[:, None] + np.arange(T + 1)]
