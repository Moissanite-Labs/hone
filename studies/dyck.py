"""Test the packed recall models as bounded Dyck-2 stores with explicit depth routing."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np


def words(seed, depth, n=256):
    """One nested chain, random interior leaf pairs, one flipped chain close on half."""
    t = 1024
    rng = np.random.default_rng(9800 + 11 * seed + 87 * t + 100000 * depth)
    gaps = rng.integers(1, 2 * depth - 1, (n, t // 2 - depth))
    gaps += gaps >= depth
    counts = np.zeros((n, 2 * depth), dtype=np.int64)
    row = np.arange(n)
    np.add.at(counts, (row[:, None], gaps), 1)
    spine = np.arange(2 * depth) + 2 * counts.cumsum(1)
    main = np.zeros((n, t), dtype=np.int8)
    main[row[:, None], spine] = 1
    opens = np.where(main, main.cumsum(1) <= depth, (1 - main).cumsum(1) % 2 == 1)
    bits = rng.integers(2, size=(n, t))
    ends = spine[:, depth:]
    bits[row[:, None], ends] = bits[row[:, None], spine[:, :depth][:, ::-1]]
    leaves = ~opens & (main == 0)
    bits[leaves] = np.roll(bits, 1, axis=1)[leaves]
    x = (bits + 2 * (~opens)).astype("u1")
    labels = bits[~opens].reshape(n, -1)
    bad = rng.permutation(n)[: n // 2]
    chosen = ends[bad, rng.integers(depth, size=len(bad))]
    x[bad, chosen] ^= 1
    valid = np.ones(n, dtype="u1")
    valid[bad] = 0
    return x, labels, valid


def measure(path, seed, depth):
    x, closes, valid = words(seed, depth)
    raw = subprocess.check_output(["build/dyck", str(path)], input=x.tobytes())
    pred = np.frombuffer(raw, "u1").reshape(len(x), -1)
    return {
        "model": path.stem,
        "depth": depth,
        "length": x.shape[1],
        "n": len(x),
        "inputs": hashlib.sha256(x.tobytes()).hexdigest(),
        "weights": hashlib.sha256(path.read_bytes()).hexdigest(),
        "membership": int((pred[:, -1] == valid).sum()),
        "outer": int((pred[:, -2] == closes[:, -1]).sum()),
        "close": int((pred[:, :-1] == closes).sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("build/recall"))
    parser.add_argument("--models", nargs="+", required=True)
    args = parser.parse_args()
    for name in args.models:
        scale, seed = name.split("-")
        if scale not in {"small", "large"}:
            raise ValueError("expected a packed Hone-X recall model")
        path = args.directory / f"{name}.bin"
        for depth in (4, 8, 12, 16):
            print(json.dumps(measure(path, int(seed), depth)), flush=True)


if __name__ == "__main__":
    main()
