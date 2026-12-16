"""Check the six test files left after excluding both generated encoding tables."""

import argparse
import json
from pathlib import Path

import torch

from honex.cpu import mix
from honex.packed import unpack
from studies.controls import rope
from studies.controls.run import evaluate
from studies.corpus import T, blocks, sha
from studies.iso import compact, expand


def subset():
    meta = json.loads(Path(__file__).with_name("splits.json").read_text())
    files = [f for f in meta["files"] if f["split"] == "test"]
    # The two generated files are last in the original fixed manifest.
    if len(files) != 8 or [f["size"] for f in files[-2:]] != [13568, 34681]:
        raise ValueError("different test split")
    n = sum((f["size"] - 1) // T for f in files[:6])
    return blocks("code", "test")[:n]


def check(path, windows):
    data = path.read_bytes()
    fmt = path.stem.split("-")[1]
    if fmt in rope.FORMATS:
        raw = compact(data, fmt)
        model = rope.unpack(expand(raw, fmt), fmt)
    else:
        raw = data
        model = unpack(raw)
        model.mix = mix
    return {
        "model": path.stem,
        "bytes": len(raw),
        "sha256": sha(raw),
        "targets": len(windows) * T,
        "test_bpb": evaluate(model, windows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    windows = subset()
    for path in args.models:
        print(json.dumps(check(path, windows)), flush=True)


if __name__ == "__main__":
    main()
