"""Verify the frozen measurements and derive the decision, without a checkpoint or network."""
import argparse
import ast
import hashlib
import json
import math
from fractions import Fraction as F
from pathlib import Path


HERE = Path(__file__).resolve().parent
CAP = 24*2**20


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def load(name):
    return json.loads((HERE/(name+".json")).read_text())


def allocation(a):
    layers = a["layers"]
    require(len(layers) == 49 and len(set(x["name"] for x in layers)) == 49, "matrix inventory")
    denom = max(F(l[f"sse{b}"]).denominator for b in (12, 16) for l in layers)
    fixed = lambda v: int(F(v)*denom)
    base = sum(l["scales"]+l["bytes12"] for l in layers)
    initial = sum(fixed(l["sse12"]) for l in layers)
    require(base == 23383808 and sum(l["scales"] for l in layers) == 478976, "side bytes")
    # Independent DP: retain only minimum distortion at each payload cost, with
    # integer numerators in one exact unit rather than the encoder's gain/mask pairs.
    opt = {0: initial}
    for l in layers:
        increment = l["bytes16"]-l["bytes12"]
        change = fixed(l["sse16"])-fixed(l["sse12"])
        require(all((F(l[f"sse{b}"])*denom).denominator == 1 for b in (12, 16)), "loss units")
        nxt = dict(opt)
        for cost, loss in opt.items():
            nxt[cost+increment] = min(nxt.get(cost+increment, loss+change), loss+change)
        opt = nxt
    candidates = sorted((base+k+(128 if k != max(opt) else 0)+(2048 if k else 0), n)
                        for k, n in opt.items())
    front, best = [], initial+1
    for cost, loss in candidates:
        if loss < best:
            front.append([cost, str(F(loss, denom))])
            best = loss
    require(front == [[c, loss] for c, _, loss in a["frontier"]], "exact Pareto frontier")

    def evaluate(mask):
        bits = [16 if mask & 1 << j else 12 for j in range(len(layers))]
        cost = sum(l["scales"]+l["bytes"+str(b)] for l, b in zip(layers, bits))
        lut = sum(8 << (b-8) for b in set(bits))
        loss = sum(fixed(l["sse"+str(b)]) for l, b in zip(layers, bits))
        return cost+lut, str(F(loss, denom))
    for cost, mask, loss in a["frontier"]:
        require(evaluate(int(mask, 16)) == (cost, loss), "invalid witness mask")
    require(a["best_to_23p8"] == next(x for x in reversed(a["frontier"]) if 5*x[0] <= 119*2**20)
            and a["best_under_24"] == next(x for x in reversed(a["frontier"]) if x[0] < CAP), "budget optima")
    return evaluate


def verify():
    for f in HERE.glob("*.py"):
        require(not any(isinstance(n, ast.Assert) for n in ast.walk(ast.parse(f.read_bytes()))),
                "optimisation-sensitive check")
    rotations, full = load("rotation"), load("full_width")
    require(len(rotations) == 4 and set(full) == set(rotations)-{"outlier"}, "tensor coverage")
    def wins(r):
        e = {a: F(v["mse"]) for a, v in r["arms"].items()}
        require(set(e) == {"int2", "rect", "shift"} and min(e.values()) >= 0, "codec coverage")
        return e["shift"] < min(e["rect"], e["int2"])
    require(all(set(rows) == {"1", "16", "64", "256", "512"} for rows in rotations.values()), "widths")
    for b, expected in (("1", (48543658837, 43590355573, 31934045141)),
                        ("16", (20317442869, 18637935061, 23293122533))):
        got = rotations["outlier"][b]["arms"]
        require(all(F(got[k]["mse"]) == F(n, 41943040000)
                    for k, n in zip(("int2", "rect", "shift"), expected)), "frozen exact anchor")
    require(not wins(rotations["outlier"]["16"]) and wins(rotations["outlier"]["1"]), "controls")
    inversion = all(wins(rows[b]) for rows in rotations.values() for b in ("256", "512"))
    a, q, t, sensitivity = load("allocation"), load("quality"), load("readout"), load("sensitivity")
    evaluate = allocation(a)
    masks = {"e8p12": 0, "e8p16": 2**49-1, "hybrid_attention": int(a["attention_mask"], 16),
             "hybrid_frontier": int(a["best_to_23p8"][1], 16)}
    for arm, mask in masks.items():
        require(q[arm]["core_bytes"] == evaluate(mask)[0], "native packing mismatch")
    costs = []
    require(len(sensitivity["candidates"]) == 53, "calibration coverage")
    for mask, row in sensitivity["candidates"].items():
        require(row["core_bytes"] == evaluate(int(mask, 16))[0] and row["targets"] == 8, "intervention")
        costs.append((row["core_bytes"], row["kl_ref_to_arm"], mask))
    nondom, best = [], float("inf")
    for _, kl, mask in sorted(costs):
        if kl < best:
            nondom.append(mask)
            best = kl
    require(nondom == sensitivity["nondominated_by_bytes_and_kl"], "intervention frontier")
    for arm, row in q.items():
        h = row["heldout"]
        require(h["targets"] == 128 and row["prefix"]["targets"] == 3 and h["kl_ref_to_arm"] >= -1e-12
                and math.isclose(math.exp(h["mean_nll"]), h["ppl"], rel_tol=1e-12), "score arithmetic")
    require(q["ternary"]["parity_top1"] == q["ternary"]["parity_fp32_top1"], "upstream parity")
    builds = load("build_parity")
    require(builds["full_capture_sha256"]["native"] ==
            hashlib.sha256((HERE/"quality.json").read_bytes()).hexdigest(), "native capture digest")
    require(builds["sanitizer_exit"] == 0 and builds["sanitizer_diagnostics"] == 0, "native sanitizer")
    parity = all(builds[b][arm] == [row["prefix_all_logits_sha256"], row["heldout"]["logits_sha256"]]
                 for b in ("avx2", "sanitized") for arm, row in q.items())
    h, tern = q["hybrid_attention"], q["ternary"]["heldout"]
    scope = load("footprint")
    nonemb = scope["arms"]["hybrid_attention"]["non_embedding_including_normalised_keys"]
    require(nonemb == h["core_bytes"]+239760+131072, "non-embedding arrays")
    quality = (nonemb < CAP and h["heldout"]["ppl"] < tern["ppl"] and
               h["heldout"]["kl_ref_to_arm"] < tern["kl_ref_to_arm"] and parity)
    require(hashlib.sha256((HERE/"readout.json").read_bytes()).hexdigest() ==
            "304c8c3e1b7fb9b6569b0fb9cc0991f541ecf407ddcf48f4c01e3e8f97f09835", "readout replay")
    routed = t["online_arena_per_skill"] == 512 and t["online_unload_max"] == 0
    for b in ("8192", "16384"):
        z = t["results"][b]
        routed &= (z["online12"]["bytes_query"] == 100 and z["h2o"]["bytes_query"] == 429
                   and z["online12"]["predictions_sha256"] == z["dense"]["predictions_sha256"]
                   and z["online12"]["hits"] == [46, 96] and z["h2o"]["hits"][0] == 27)
    return dict(verdict="PROMOTE_TO_STAGE2_READY" if inversion and quality and routed else "FALSIFIED",
                dry_run_only=True, jobs_submitted=0, spend_usd=0, wide_rotation_pass=inversion,
                trained_full_width_wins=all(wins(v["1024"]) for v in full.values()),
                packed_hybrid_fits=h["core_bytes"] < CAP, hybrid_quality_pass=quality,
                attention_non_embedding_arrays_including_normalised_keys_bytes=nonemb,
                all_build_logits_identical=parity, routed_readout_pass=routed,
                query_only_ratio=str(F(429, 100)), bytes_per_snapshot_refresh=500,
                charged_bytes_at_eight_queries=str(F(100)+F(500, 8)),
                charged_gain_at_eight_queries=str(F(429)/(100+F(500, 8))),
                queries_for_3x=math.ceil(F(500, 429//3-100)),
                original_dense_master_available=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--derive", action="store_true")
    args = p.parse_args()
    result = verify()
    if not args.derive:
        require(result == load("stage1_w3_verdict"), "published decision mismatch")
    print(json.dumps(result, sort_keys=True, indent=2))
