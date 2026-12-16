"""Exact whole-matrix byte/distortion frontier at inherited row scales."""
import hashlib
import json
import runpy
from fractions import Fraction as F
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
lat = runpy.run_path(str(HERE/"lattice.py"))
inp = runpy.run_path(str(HERE/"inputs.py"))
check = inp["check"]
POW = 3**np.arange(8, dtype="i4")
DIGITS = (np.arange(243)[:, None]//(3**np.arange(5)) % 3).astype("i1")
CAP = 24*2**20


def maps():
    trits = np.arange(6561)[:, None]//POW % 3-1
    result = {}
    for bits in (12, 16):
        book = lat["shifted_book"](lat["table"](bits))
        bt = book.T.astype("f4")
        norm = (bt**2).sum(0)
        words = np.concatenate([(8*z.astype("f4")@bt-norm).argmax(1)
                                for z in np.array_split(trits, 104)]).astype("<u2")
        result[bits] = words, ((4*trits-book[words])**2).sum(1)
    return result


def tiles(src, k):
    for start in range(0, len(src), 128):
        z = DIGITS[src[start:start+128]].reshape(-1, 5*src.shape[1])[:, :k].reshape(-1, k//8, 8)
        yield start, z@POW


def frontier(layers):
    base = sum(i["bytes12"]+i["scales"] for i in layers)
    initial = sum(F(i["sse12"]) for i in layers)
    # A mask denotes a set of independently upgraded projections. At equal byte
    # cost keep the greatest SSE reduction; integer costs exclude both LUTs here.
    states = {0: (F(0), 0)}
    for j, layer in enumerate(layers):
        delta = F(layer["sse12"])-F(layer["sse16"])
        cost = layer["bytes16"]-layer["bytes12"]
        for b, (gain, mask) in list(states.items()):
            candidate = gain+delta, mask | 1 << j
            if b+cost not in states or candidate[0] > states[b+cost][0]:
                states[b+cost] = candidate
    points = []
    lowest = None
    for b, (gain, mask) in sorted(states.items()):
        n = base+b+(128 if mask != (1 << len(layers))-1 else 0)+(2048 if mask else 0)
        loss = initial-gain
        if lowest is None or loss < lowest:
            points.append([n, hex(mask), str(loss)])
            lowest = loss
    check(all(x[0] < y[0] for x, y in zip(points, points[1:])), "non-monotone true cost")
    return points


def measure():
    m, views = inp["package"]()
    books = maps()
    layers = []
    hashes = {b: hashlib.sha256() for b in books}
    for key, rec in sorted(m["entries"].items()):
        if rec["kind"] != "ternary5_packed":
            continue
        name, k, n = key.removesuffix(".packed"), rec["K"], rec["M"]
        check(k % 16 == 0, "packing alignment")
        scales = views[name+".row_scale"]
        row = dict(name=name, scales=scales.nbytes, bytes12=n*k*12//64, bytes16=n*k*16//64)
        losses = {b: F(0) for b in books}
        for j, ix in tiles(views[key], k):
            mult = [F(float(s))**2/16 for s in scales[j:j+len(ix)]]
            for b, (words, err) in books.items():
                packed = lat["pack"](words[ix], b)
                hashes[b].update(packed)
                losses[b] += sum(s*int(e) for s, e in zip(mult, err[ix].sum(1)))
        layers.append(dict(row, sse12=str(losses[12]), sse16=str(losses[16])))
    check(len(layers) == 49 and [h.hexdigest() for h in hashes.values()] == [
        "46bd636d63ef5d1c69ef1be1383ede172a2f3ee28bcb7b40bcfb0ef89dcaa0ab",
        "7c300efbaf1284806c2db104a87c1ee1c49e9a35ff6d1aa60fa2d3eb08b8144a"], "packed digests")
    points = frontier(layers)
    return dict(layers=layers, frontier=points, objective="sum of squared weight errors",
                mask_order="least significant bit is first layer", frontier_fields=["bytes", "mask", "sse"],
                attention_mask=hex(sum(1 << j for j, l in enumerate(layers) if ".attn." in l["name"])),
                best_to_23p8=next(p for p in reversed(points) if 5*p[0] <= 119*2**20),
                best_under_24=next(p for p in reversed(points) if p[0] < CAP))


if __name__ == "__main__":
    print(json.dumps(measure(), indent=2))
