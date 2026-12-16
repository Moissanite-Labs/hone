"""Exact distortion in the original units, including the irrational H512 normalisation."""
import argparse
import itertools
import json
import math
import random
import runpy
from fractions import Fraction as F
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
lat = runpy.run_path(str(HERE / "lattice.py"))
inp = runpy.run_path(str(HERE / "inputs.py"))
check = inp["check"]
WIDTHS = (1, 16, 64, 256, 512)
ANCHORS = {
    1: ("48543658837/41943040000", "43590355573/41943040000", "31934045141/41943040000"),
    16: ("20317442869/41943040000", "18637935061/41943040000", "23293122533/41943040000"),
}


def transform(a, b):
    # Use the shortest complete cyclic tiling. No truncation, padding or split crossing.
    flat = a.ravel()
    n = b // math.gcd(b, len(flat))
    z = np.tile(flat, n).reshape(-1, b)
    size = 1
    while size < b:
        v = z.reshape(-1, 2, size)
        left, right = v[:, 0].copy(), v[:, 1].copy()
        v[:, 0], v[:, 1] = left + right, left - right
        size *= 2
    check(sum(int(v)**2 for v in z.flat) == n*b*sum(int(v)**2 for v in flat), "FWHT energy")
    return z.reshape(-1, 8)


def steps(ref, b):
    # Round once in numerator coordinates (ties to the lower integer).
    for k in range(8, 161):
        squared = (ref*k)**2*b
        lo = math.isqrt(squared)//32
        yield lo + int(4*squared > (32*(2*lo+1))**2)


def measure(x, y, unit, b, ref, book):
    grid = list(steps(ref, b))
    # Every scalar SSE term accumulates in Python integers. Bound the vectorised inner sum.
    bound = 8*8*int(np.abs(book).max())*max(int(np.abs(x).max()), int(np.abs(y).max()))
    bound += 8*int(np.abs(book).max())**2*max(grid)
    check(bound*max(len(x), len(y)) < 2**63 and min(grid) > 0, "integer range")
    def term(s, dots, norms):
        return s*int((s*norms-dots).min(axis=1).sum())
    dots, norms = lat["support"](x, book)
    step = min(grid, key=lambda s: term(s, dots, norms))
    dots, norms = lat["support"](y, book)
    sse = 16*sum(int(i)**2 for i in y.flat) + term(step, dots, norms)
    check(sse >= 0, "negative SSE")
    return {"mse": str(F(sse, 16*unit**2*b*y.size)), "numerator_step": step}


def tensors():
    manifest, views = inp["package"]()
    check(manifest["config"]["d_model"] == 1024, "width")
    for name in ("core.blocks.0.attn.wq", "core.blocks.3.attn.wv", "core.blocks.5.ffn.w_gate"):
        key = name+".packed"
        src = views[key]
        k = manifest["entries"][key]["K"]
        ids = random.Random(71511).sample(range(len(src)), 8)
        others = sorted(set(range(len(src))) - set(ids))
        ids += random.Random(71512).sample(others, 32)
        trits = (src[ids, :, None]//(3**np.arange(5)) % 3-1).reshape(40, -1)[:, :k]
        sc = [F(float(z)) for z in views[name+".row_scale"][ids]]
        u = max(z.denominator for z in sc)
        w = trits*np.array([int(z*u) for z in sc])[:, None]
        ref = 2**int(round(math.log2(np.sqrt(np.mean(w[:8].astype("f8")**2)))))
        yield name, (w[:8], w[8:], u, ref)


def run(full_width=False):
    inputs = []
    if not full_width:
        x, u = lat["samples"](71511, 1024)["outlier"]
        y, _ = lat["samples"](71512, 10000)["outlier"]
        inputs.append(("outlier", (x, y, u, u)))
    # A Cartesian scalar book is separable; using its finite support keeps one common oracle.
    books = {"int2": np.array(list(itertools.product((-6, -2, 2, 6), repeat=8)), "i1"),
             "rect": 2*lat["book"](), "shift": lat["shifted_book"](lat["table"](16))}
    rows = {}
    for name, (a, v, unit, ref) in [*inputs, *tensors()]:
        rows[name] = {}
        for b in ((1024,) if full_width else WIDTHS):
            cal, test = transform(a, b), transform(v, b)
            row = {arm: measure(cal, test, unit, b, ref, book) for arm, book in books.items()}
            if name == "outlier" and b in ANCHORS:
                check(tuple(r["mse"] for r in row.values()) == ANCHORS[b], "frozen anchors")
            rows[name][b] = dict(arms=row, unique_source_coordinates=v.size,
                                 scored_coordinates=test.size, unit=unit, reference=ref)
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--full-width", action="store_true", help="only the trained 1024-wide tensors")
    print(json.dumps(run(cli.parse_args().full_width), indent=2))
