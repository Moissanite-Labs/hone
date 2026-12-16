"""Read the pinned deployment package; never persist a decoded weight."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np


REV = "831c08dee7f186323389fd70d6a515c87de7b116"
MANIFEST = "535b79eefa06efeecb02b513a5720d428ca2831e23727327b8ddd0e0f51797d7"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def package():
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and os.environ.get("OMP_NUM_THREADS") == "4",
          "set CPU-only execution and four OpenMP threads")
    root = Path(os.environ["CHECKPOINT_DIR"])
    raw = (root / "manifest.json").read_bytes()
    check(digest(raw) == MANIFEST, "manifest digest")
    manifest = json.loads(raw)
    binary = (root / manifest["binary_file"]).read_bytes()
    check(digest(binary) == manifest["binary_sha256"], "binary digest")
    views = {k: np.ndarray(v["shape"], v["dtype"], binary, v["offset"])
             for k, v in manifest["entries"].items()}
    return manifest, views
