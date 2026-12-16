"""Losslessly compact RoPE scale fields to the two exact Hone-X byte counts."""

import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from studies.controls.rope import FORMATS

SIZES = {"small": 139456, "large": 414352}


@lru_cache(maxsize=4)
def _layout(fmt):
    """Return positions of the omitted sign bits. The layout depends only on shape."""
    spec = FORMATS[fmt]
    d, f = spec.d, spec.width
    layer = [(d,), (3 * d, d), (d, d), (d,), (f, d), (d, f)]
    size = np.dtype(spec.scalar).itemsize
    n = 0
    scales, gains = [], []
    for shape in [(256, d), *layer, *layer, (d,), (256, d)]:
        if len(shape) == 1:
            count = d
            target = gains
        else:
            rows, cols = shape
            n += spec.bits * rows * cols // 8
            group = cols if spec.bits == 8 else (28 if d == 112 and rows != 256 else 16)
            count = rows * ((cols + group - 1) // group)
            target = scales
        target.extend(range(n + size - 1, n + count * size, size))
        n += size * count
    missing = (n - SIZES[fmt[:-1]]) * 8
    if n != spec.nbytes or not 0 < missing <= len(scales) + len(gains):
        raise ValueError("inconsistent layout")
    return np.asarray((scales + gains)[:missing])


def compact(data, fmt):
    if len(data) != FORMATS[fmt].nbytes:
        raise ValueError("wrong size")
    u = np.frombuffer(data, dtype=np.uint8)
    positions = _layout(fmt)
    if np.any(u[positions] & 128):
        raise ValueError("expected nonnegative fields")
    lower = np.unpackbits(u[positions].reshape(-1, 1), axis=1)[:, 1:]
    return np.delete(u, positions).tobytes() + np.packbits(lower).tobytes()


def expand(data, fmt):
    if len(data) != SIZES[fmt[:-1]]:
        raise ValueError("wrong compact size")
    positions = _layout(fmt)
    result = np.empty(FORMATS[fmt].nbytes, dtype=np.uint8)
    keep = np.ones(len(result), dtype=bool)
    keep[positions] = False
    u = np.frombuffer(data, dtype=np.uint8)
    cut = len(result) - len(positions)
    result[keep] = u[:cut]
    lower = np.unpackbits(u[cut:]).reshape(-1, 7)
    result[positions] = np.packbits(np.pad(lower, ((0, 0), (1, 0))), axis=1).ravel()
    return result.tobytes()


def measure(path, fmt):
    data = path.read_bytes()
    raw = compact(data, fmt)
    if expand(raw, fmt) != data:
        raise ValueError("lossy sign coding")
    return {
        "model": path.stem,
        "bytes": len(raw),
        "original_sha256": hashlib.sha256(data).hexdigest(),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls", type=Path, default=Path("build/controls"))
    parser.add_argument("--recall", type=Path, default=Path("build/recall"))
    args = parser.parse_args()
    for fmt in FORMATS:
        for seed in (17, 61, 103):
            for task in ("text", "code"):
                for suffix in ["", "-gptq"] if fmt.endswith("2") else [""]:
                    path = args.controls / f"{task}-{fmt}-{seed}{suffix}.bin"
                    print(json.dumps(measure(path, fmt)))
            print(json.dumps(measure(args.recall / f"{fmt}-{seed}.bin", fmt)))


if __name__ == "__main__":
    main()
