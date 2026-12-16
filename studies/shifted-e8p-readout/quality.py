"""Paired full-depth, teacher-forced forward passes on the pinned deployment."""
import argparse
import ctypes as ct
import hashlib
import importlib.util
import json
import os
import runpy
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
alloc = runpy.run_path(str(HERE/"allocation.py"))
lat, inp, check = (alloc[k] for k in ("lat", "inp", "check"))
VAL_SHA = "9124f9c90dc048b72e3445d414669ad71c1cffcbd849245ff80dd8a5677f8974"


def runtime():
    root = Path(os.environ["RUNTIME_ROOT"])
    for path, sha in (("export_sram.py", "ab9f6921ad45bff99a64867f9bbc11bd8abc10d77673270ee74e16dcdb576a51"),
                      ("csrc/hone_sram_lut.c", "d30ba294576d2a90bb302e710ee10dbbc4faee361b1750c765cd305da5f13ee1")):
        check(inp["digest"]((root/path).read_bytes()) == sha, "runtime source digest")
    spec = importlib.util.spec_from_file_location("pinned_export", root/"export_sram.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, mod.HoneCpuSramRuntime(os.environ["CHECKPOINT_DIR"])


def library(path):
    lib = ct.CDLL(str(path.resolve()))
    fn = lib.e8p_gemv
    fn.argtypes = [ct.c_void_p]*4+[ct.c_float, ct.c_void_p, ct.c_size_t, ct.c_size_t, ct.c_uint]
    fn.restype = ct.c_int
    return fn


def configure(arm, plan, maps, gemv):
    mod, rt = runtime()
    rows = plan["layers"]
    true_ternary = rt.manifest["accounting"]["total_ternary_bytes"]
    if arm == "ternary":
        return rt, true_ternary
    dense = arm == "fp16_reconstruction"
    mask = {"e8p12": 0, "hybrid_attention": int(plan["attention_mask"], 16),
            "hybrid_frontier": int(plan["best_to_23p8"][1], 16), "e8p16": (1 << len(rows))-1}.get(arm, 0)
    tables, params = {}, {}
    weight_bytes = 0
    for i, layer in enumerate(rows):
        name = layer["name"]
        key = name+".packed"
        src = rt._views.pop(key)
        scale = rt._views[name+".row_scale"].copy()
        k, m = rt.entries[key]["K"], len(src)
        bits = 16 if mask & (1 << i) else 12
        if dense:
            w = np.empty((m, k), "f2")
            for j in range(0, m, 128):
                z = alloc["DIGITS"][src[j:j+128]].reshape(-1, src.shape[1]*5)[:, :k]
                w[j:j+len(z)] = (z-1)*scale[j:j+len(z), None]
        else:
            if bits not in tables:
                tables[bits] = lat["table"](bits)
            w = np.empty((m, k*bits//64), "u1")
            for j, ix in alloc["tiles"](src, k):
                w[j:j+len(ix)] = lat["pack"](maps[bits][0][ix], bits)
        weight_bytes += w.nbytes + (0 if dense else scale.nbytes)
        params[name] = w, scale, k, bits
    # Keep only serving weights and auxiliaries reachable through the runtime.
    rt._views = {key: val.copy() for key, val in rt._views.items()
                 if rt.entries[key]["kind"] != "ternary5_scale"}
    rt._buf = None
    bank = "core.memory.values"
    bb = params[bank][3]
    # The upstream forward uses membership of the packed key to enable v_out.
    for name, (weight, scale, _, _) in params.items():
        rt._views[name+".packed"], rt._views[name+".row_scale"] = weight, scale

    def gather(w, sc, ids, k):
        if dense:
            return w[ids].astype("f4")
        z = lat["decode_rows"](lat["unpack"](w[ids], bb), tables[bb]).reshape(len(ids), k)
        return z*(sc[ids, None]*np.float32(.25))

    def linear(name, x):
        w, sc, k, bits = params[name]
        if dense:
            return w.astype("f4") @ x.astype("f4")
        sx = np.float32(np.abs(x).max()/127) or np.float32(1)
        act = np.ascontiguousarray(np.rint(x/sx).clip(-127, 127), "i1")
        out = np.empty(len(w), "f4")
        check(gemv(w.ctypes.data, tables[bits].ctypes.data, act.ctypes.data, sc.ctypes.data, sx,
                   out.ctypes.data, len(w), k, bits) == 1, "packed GEMV")
        return out

    # Check the integer dot against an independent vector reconstruction on
    # each matrix, in addition to the build's native wire-format self-test.
    if not dense:
        for name, (w, sc, k, bits) in params.items():
            x = (np.arange(k) % 255-127).astype("i4")
            ids = [0, len(w)//2, len(w)-1]
            q = lat["decode_rows"](lat["unpack"](w[ids], bits), tables[bits]).reshape(-1, k)
            want = (q.astype("i4")@x).astype("f4")*(np.float32(.25)*sc[ids])
            check(np.array_equal(linear(name, x.astype("f4"))[ids], want), "trained row dot")
    mod._unpack_ternary5_rows = gather
    rt.c11_linear = linear
    return rt, weight_bytes+sum(t.nbytes for t in tables.values())


def forward(rt, ids):
    state = rt.init_decode_state(max_len=len(ids))
    logits = np.stack([rt.decode_token(int(i), state, early_exit=False)[0] for i in ids])
    check(np.isfinite(logits).all(), "nonfinite logits")
    return logits


def logprob(a):
    z = a.astype("f8")
    z -= z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def scores(a, ref, labels):
    l, r = logprob(a), logprob(ref)
    nll = -l[np.arange(len(labels)), labels]
    kl = (np.exp(r)*(r-l)).sum(1)
    return dict(targets=len(labels), mean_nll=float(nll.mean()), ppl=float(np.exp(nll.mean())),
                kl_ref_to_arm=float(kl.mean()), top1_matches=int((a.argmax(1)==ref.argmax(1)).sum()),
                logits_sha256=inp["digest"](a.astype("<f4").tobytes()))


def run(planpath, libpath, valpath):
    if "LD_PRELOAD" in os.environ:
        os.environ.pop("LD_PRELOAD")
    manifest, views = inp["package"]()
    del views
    root = Path(os.environ["CHECKPOINT_DIR"])
    parity = root/manifest["parity_file"]
    check(inp["digest"](parity.read_bytes()) == manifest["parity_sha256"], "parity digest")
    with np.load(parity, allow_pickle=False) as p:
        prefix, orig, qat = p["sample_ids"][0], p["ref_logits_fp32"], p["ref_logits_int8emb"]
    seqs = []
    if valpath:
        raw = valpath.read_bytes()
        check(hashlib.sha256(raw).hexdigest() == VAL_SHA, "validation digest")
        ids = np.frombuffer(raw, "<u2")
        check(np.array_equal(ids[:4], prefix), "parity prefix origin")
        for start in (256, 66048, 131840, 197632):
            seqs.append(ids[start:start+33])
    plan, maps, gemv = json.loads(planpath.read_text()), alloc["maps"](), library(libpath)
    rows, reference = {}, None
    for arm in ("fp16_reconstruction", "ternary", "e8p12", "hybrid_attention", "hybrid_frontier", "e8p16"):
        rt, size = configure(arm, plan, maps, gemv)
        a = forward(rt, prefix)
        row = dict(core_bytes=size, prefix=scores(a[:-1], orig[:-1], prefix[1:]),
                   parity_top1=a.argmax(1).tolist(), parity_fp32_top1=orig.argmax(1).tolist(),
                   parity_max_abs_qemb=float(abs(a-qat).max()),
                   prefix_all_logits_sha256=inp["digest"](a.tobytes()))
        if seqs:
            batch = np.concatenate([forward(rt, seq[:-1]) for seq in seqs])
            if reference is None:
                reference = batch
            row["heldout"] = scores(batch, reference, np.concatenate([seq[1:] for seq in seqs]))
        rows[arm] = row
        del rt
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("allocation", type=Path)
    p.add_argument("library", type=Path)
    p.add_argument("--validation", type=Path)
    args = p.parse_args()
    print(json.dumps(run(args.allocation, args.library, args.validation), indent=2))
