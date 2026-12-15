"""One-matrix interventions on disjoint calibration windows, not an additive logit model."""
import argparse
import json
import runpy
from pathlib import Path

import numpy as np


Q = runpy.run_path(str(Path(__file__).with_name("quality.py")))
check = Q["check"]


def run(planfile, library, val):
    p = json.loads(planfile.read_text())
    layers = p["layers"]
    bits = {z["name"]: 1 << j for j, z in enumerate(layers)}
    bank = "core.memory.values"
    raw = val.read_bytes()
    check(Q["inp"]["digest"](raw) == Q["VAL_SHA"], "validation digest")
    data = np.frombuffer(raw, "<u2")
    seqs = [data[s:s+5] for s in (8192, 147456)]
    labels = np.concatenate([s[1:] for s in seqs])
    maps, gemv = Q["alloc"]["maps"](), Q["library"](library)
    source, _ = Q["configure"]("ternary", p, maps, gemv)

    def batch(rt):
        return np.concatenate([Q["forward"](rt, s[:-1]) for s in seqs])
    ref = batch(source)
    rt, _ = Q["configure"]("e8p12", p, maps, gemv)
    high, _ = Q["configure"]("e8p16", p, maps, gemv)
    linear = [rt.c11_linear, high.c11_linear]
    namespaces = [r._memory_1tok.__globals__ for r in (rt, high)]
    gathers = [ns["_unpack_ternary5_rows"] for ns in namespaces]
    weights = [r._views[bank+".packed"] for r in (rt, high)]
    mask = 0

    def dispatch(name, x):
        return linear[int(bool(mask & bits[name]))](name, x)
    rt.c11_linear = dispatch
    candidates = {}
    for mask in [0, *bits.values(), int(p["attention_mask"], 16),
                 int(p["best_to_23p8"][1], 16), (1 << len(bits))-1]:
        high_bank = int(bool(mask & bits[bank]))
        namespaces[0]["_unpack_ternary5_rows"] = gathers[high_bank]
        rt._views[bank+".packed"] = weights[high_bank]
        choice = [16 if mask & bits[l["name"]] else 12 for l in layers]
        size = sum(l["scales"]+l[f"bytes{b}"] for l, b in zip(layers, choice))
        size += sum(8 << (b-8) for b in set(choice))
        candidates[hex(mask)] = dict(core_bytes=size, **Q["scores"](batch(rt), ref, labels))
    frontier = []
    best = float("inf")
    for key, row in sorted(candidates.items(), key=lambda kv: (kv[1]["core_bytes"], kv[1]["kl_ref_to_arm"])):
        if row["kl_ref_to_arm"] < best:
            frontier.append(key)
            best = row["kl_ref_to_arm"]
    return dict(reference="deployed ternary", calibration_offsets=[8192, 147456], targets=8,
                candidates=candidates, nondominated_by_bytes_and_kl=frontier)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "library", "validation"):
        parser.add_argument(name, type=Path)
    arg = parser.parse_args()
    print(json.dumps(run(arg.plan, arg.library, arg.validation), indent=2))
