#!/usr/bin/env python3
"""Exact-rational certificate for a looped-layer braid.

One synthetic configuration combines four guards that are usually checked
separately: split loop projections with untied per-loop cache slots, a
dual-pass Hessian with ridge damping, a 4x4 doubly stochastic mixing
matrix in scaled integers, and a monotonic per-slot doorbell sequence.
All arithmetic here is exact (integers or Fraction). No floating point,
no bare asserts: failures are reported as data.
"""
import argparse
import copy
import json
import sys
from fractions import Fraction
from itertools import product

LOOPS = 2
PRELUDE = 1
CORE = 3
CODA = 1
EPOCH = 7
BIRK_DEN = 131072
A_NUM16 = 1  # damping a = 1/16
GAMMA = Fraction(1, 2)
HK = 16
HV = 32
HEADER_BYTES = 24
MAGIC = 0x42444C48  # "HLDB" little-endian

H0S = [[32, 4, 0, 0], [4, 24, 4, 0], [0, 4, 20, 4], [0, 0, 4, 16]]
H1S = [[18, 14, 10, 0], [14, 30, 12, 0], [10, 12, 26, 14], [0, 0, 14, 22]]
H0 = [[Fraction(v, 16) for v in row] for row in H0S]
H1 = [[Fraction(v, 16) for v in row] for row in H1S]


def birk_clean():
    return [[65536 if j in (i, (i + 1) % 4) else 0 for j in range(4)]
            for i in range(4)]


def heff_frac(gamma=GAMMA, a=Fraction(1, 16)):
    return [[H0[i][j] + gamma * H1[i][j] + (a if i == j else Fraction(0))
             for j in range(4)] for i in range(4)]


def heff_num(gamma_num=1, gamma_den=2, a_num16=A_NUM16):
    """Heff scaled by 32*gamma_den as an integer matrix."""
    scale = 32 * gamma_den
    out = []
    for i in range(4):
        row = []
        for j in range(4):
            v = Fraction(scale, 16) * H0S[i][j]
            v += Fraction(scale * gamma_num, 16 * gamma_den) * H1S[i][j]
            if i == j:
                v += Fraction(scale * a_num16, 16)
            row.append(v)
        out.append(row)
    return out


def slot_seq(section, loop, layer):
    phys = layer if section != 1 else PRELUDE + layer
    if section == 2:
        phys = PRELUDE + LOOPS * CORE + layer
    return EPOCH * 65536 + phys * 16 + loop * 4 + 1


def slot_cache(section, loop, layer):
    if section == 0:
        return layer
    if section == 1:
        return PRELUDE + loop * CORE + layer
    return PRELUDE + LOOPS * CORE + layer


def build_header(loop=1, layer=2):
    hdr = bytearray(HEADER_BYTES)
    hdr[0:4] = MAGIC.to_bytes(4, "little")
    hdr[4] = 1
    hdr[5] = 15
    hdr[6] = loop
    hdr[7] = layer
    cache = slot_cache(1, loop, layer)
    hdr[8:10] = cache.to_bytes(2, "little")
    hdr[10:12] = (PRELUDE + CORE + CODA).to_bytes(2, "little")
    seq = slot_seq(1, loop, layer)
    hdr[12:16] = seq.to_bytes(4, "little")
    hdr[16:20] = BIRK_DEN.to_bytes(4, "little")
    hdr[20:24] = (A_NUM16 * 4096).to_bytes(4, "little")
    return bytes(hdr)


def clean_case():
    slots = []
    for layer in range(PRELUDE):
        slots.append([0, 0, layer, slot_cache(0, 0, layer),
                      slot_seq(0, 0, layer), EPOCH])
    for loop in range(LOOPS):
        for layer in range(CORE):
            slots.append([1, loop, layer, slot_cache(1, loop, layer),
                          slot_seq(1, loop, layer), EPOCH])
    for layer in range(CODA):
        slots.append([2, 0, layer, slot_cache(2, 0, layer),
                      slot_seq(2, 0, layer), EPOCH])
    return {
        "config": [LOOPS, PRELUDE, CORE, CODA, EPOCH, BIRK_DEN, A_NUM16],
        "header": build_header(),
        "slots": slots,
        "birk": birk_clean(),
        "H0s": copy.deepcopy(H0S),
        "H1s": copy.deepcopy(H1S),
        "heff": [[int(v) for v in row] for row in heff_num()],
        "gdn_mode": 0,
    }


def bareiss_det(m):
    n = len(m)
    a = [row[:] for row in m]
    sign = 1
    prev = 1
    for k in range(n - 1):
        if a[k][k] == 0:
            swap = -1
            for r in range(k + 1, n):
                if a[r][k] != 0:
                    swap = r
                    break
            if swap < 0:
                return 0
            a[k], a[swap] = a[swap], a[k]
            sign = -sign
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                num = a[i][j] * a[k][k] - a[i][k] * a[k][j]
                if num % prev != 0:
                    return None
                a[i][j] = num // prev
        prev = a[k][k]
        for i in range(k + 1, n):
            a[i][k] = 0
    return sign * a[n - 1][n - 1]


def leading_minors(m):
    out = []
    for k in range(1, 5):
        sub = [row[:k] for row in m[:k]]
        out.append(bareiss_det(sub))
    return out


def displacement_min(heff_scale32):
    best = None
    for v in product((-1, 0, 1), repeat=4):
        if not any(v):
            continue
        val = 0
        for i in range(4):
            for j in range(4):
                val += v[i] * heff_scale32[i][j] * v[j]
        if best is None or val < best:
            best = val
    return Fraction(best, 64)


def gdn_mispairs():
    modulo_bad = 0
    contiguous_bad = 0
    for vh in range(HV):
        qh_modulo = vh % HK
        qh_claimed = vh % HK
        if qh_claimed != qh_modulo:
            modulo_bad += 1
        if vh // (HV // HK) != vh % HK:
            contiguous_bad += 1
    return modulo_bad, contiguous_bad


def verify(case):
    reasons = []
    stats = {}
    loops, prelude, core, coda, epoch, birk_den, a_num16 = case["config"]
    hdr = case["header"]
    stats["header_bytes"] = len(hdr)
    if len(hdr) != HEADER_BYTES:
        reasons.append("header_size")
    else:
        if int.from_bytes(hdr[0:4], "little") != MAGIC:
            reasons.append("header_magic")
        if hdr[4] != 1:
            reasons.append("header_version")
        if hdr[5] != 15:
            reasons.append("header_flags")
        h_loop, h_layer = hdr[6], hdr[7]
        h_cache = int.from_bytes(hdr[8:10], "little")
        h_phys = int.from_bytes(hdr[10:12], "little")
        h_seq = int.from_bytes(hdr[12:16], "little")
        h_den = int.from_bytes(hdr[16:20], "little")
        h_a = int.from_bytes(hdr[20:24], "little")
        if h_phys != prelude + core + coda:
            reasons.append("header_phys")
        if h_den != birk_den:
            reasons.append("header_den")
        if h_a != a_num16 * 4096:
            reasons.append("header_a")
        if h_loop >= loops or h_layer >= core:
            reasons.append("header_slot_range")
        else:
            if h_cache != prelude + h_loop * core + h_layer:
                reasons.append("header_cache")
            want_seq = epoch * 65536 + (prelude + h_layer) * 16 + h_loop * 4 + 1
            if h_seq != want_seq:
                reasons.append("header_seq")
    slots = case["slots"]
    expected_total = prelude + loops * core + coda
    stats["cache_slots"] = len(slots)
    caches = [s[3] for s in slots]
    stats["cache_distinct"] = len(set(caches))
    if len(slots) != expected_total:
        reasons.append("slot_count")
    if stats["cache_distinct"] != len(slots):
        reasons.append("cache_collision")
    doorbell_ok = True
    last_seq = {}
    for section, loop, layer, cache, seq, ep in slots:
        if section == 1:
            want = prelude + loop * core + layer
        elif section == 0:
            want = layer
        else:
            want = prelude + loops * core + layer
        if cache != want:
            reasons.append("cache_formula")
            doorbell_ok = False
        if ep != epoch:
            reasons.append("doorbell_epoch")
            doorbell_ok = False
        phys = layer if section == 0 else (prelude + layer if section == 1
                                           else prelude + loops * core + layer)
        want_seq = epoch * 65536 + phys * 16 + loop * 4 + 1
        if seq != want_seq:
            reasons.append("doorbell_seq")
            doorbell_ok = False
        key = (section, layer)
        if section == 1:
            if key in last_seq and seq <= last_seq[key]:
                reasons.append("doorbell_monotonic")
                doorbell_ok = False
            last_seq[key] = seq
    stats["doorbell_ok"] = 1 if doorbell_ok and not reasons else 0
    birk = case["birk"]
    margin = 0
    for i in range(4):
        margin = max(margin, abs(sum(birk[i]) - birk_den))
        margin = max(margin, abs(sum(birk[r][i] for r in range(4)) - birk_den))
    stats["birkhoff_den"] = birk_den
    stats["birkhoff_margin"] = margin
    if margin != 0:
        reasons.append("birkhoff_margin")
    if any(v < 0 for row in birk for v in row):
        reasons.append("birkhoff_negative")
    heff = case["heff"]
    expected = [[int(v) for v in row] for row in heff_num(1, 2, a_num16)]
    if heff != expected:
        reasons.append("heff_mismatch")
    for name in ("H0s", "H1s"):
        m = case[name]
        if any(m[i][j] != m[j][i] for i in range(4) for j in range(4)):
            reasons.append(name + "_asymmetric")
    if any(heff[i][j] != heff[j][i] for i in range(4) for j in range(4)):
        reasons.append("heff_asymmetric")
    minors = leading_minors(case["heff"])
    stats["heff_minors"] = minors
    spd = all(v is not None and v > 0 for v in minors)
    stats["pcwsc_spd"] = 1 if spd else 0
    if not spd:
        reasons.append("heff_not_spd")
    dmin = displacement_min(case["heff"])
    stats["displacement_min"] = str(dmin)
    if dmin <= 0:
        reasons.append("displacement")
    mod_bad, cont_bad = gdn_mispairs()
    stats["kv_mispairs_modulo"] = mod_bad
    stats["kv_mispairs_contiguous"] = cont_bad
    if case["gdn_mode"] != 0:
        reasons.append("gdn_mode")
    stats["doorbell_ok"] = 1 if (doorbell_ok and "cache_formula" not in reasons
                                  and "doorbell_epoch" not in reasons
                                  and "doorbell_seq" not in reasons
                                  and "doorbell_monotonic" not in reasons) else 0
    return (len(reasons) == 0), reasons, stats


def mutant_case(mid):
    case = clean_case()
    cat = mid // 10
    k = mid % 10
    if cat == 0:  # KV cache aliasing
        i = k % len(case["slots"])
        j = (i + 1 + (k // len(case["slots"]))) % len(case["slots"])
        case["slots"][i][3] = case["slots"][j][3]
    elif cat == 1:  # doorbell stale / replay / non-monotonic
        core_slots = [s for s in case["slots"] if s[0] == 1]
        s = core_slots[k % len(core_slots)]
        if k % 3 == 0:
            s[4] -= 16
        elif k % 3 == 1:
            s[5] += 1
            s[4] += 65536
        else:
            s[4] -= 4
    elif cat == 2:  # Birkhoff margin breaks
        i, j = k % 4, (k + 1) % 4
        if k % 4 == 0:
            case["birk"][i][j] -= 32768
        elif k % 4 == 1:
            case["birk"][i][j] += 16384
        elif k % 4 == 2:
            case["birk"][i][j] = -16384
        else:
            case["birk"][i][j] = (case["birk"][i][j] // 16384) * 16384 + 8192
    elif cat == 3:  # PC-WSC damping / gamma / symmetry breaks
        if k % 5 == 0:
            case["heff"] = [[int(v) for v in row]
                            for row in heff_num(1, 2, -1)]
        elif k % 5 == 1:
            case["heff"] = [[int(v) for v in row]
                            for row in heff_num(-1, 2, A_NUM16)]
        elif k % 5 == 2:
            case["heff"][0][1] += 8
        elif k % 5 == 3:
            case["heff"][k % 4][k % 4] = 0
            case["heff"] = [[int(v) for v in row]
                            for row in heff_num(1, 2, 256)]
        else:
            case["H0s"][0][1] += 4
    elif cat == 4:  # header corruption
        hdr = bytearray(case["header"])
        if k == 0:
            hdr[0] ^= 1
        elif k == 1:
            hdr[4] = 2
        elif k == 2:
            hdr[5] = 7
        elif k == 3:
            hdr[5] = 31
        elif k == 4:
            hdr[16:20] = (65536).to_bytes(4, "little")
        elif k == 5:
            hdr[20:24] = (8192).to_bytes(4, "little")
        elif k == 6:
            hdr[8:10] = (99).to_bytes(2, "little")
        elif k == 7:
            hdr[6] = 9
        elif k == 8:
            hdr = hdr[:23]
        else:
            hdr[12:16] = (12345).to_bytes(4, "little")
        case["header"] = bytes(hdr)
    else:  # structural breaks
        if k == 0:
            case["gdn_mode"] = 1
        elif k == 1:
            case["slots"] = case["slots"][:-1]
        elif k == 2:
            case["slots"][1][2] = case["slots"][2][2]
            case["slots"][1][3] = case["slots"][2][3]
        elif k == 3:
            case["config"][5] = 65536
        elif k == 4:
            case["config"][4] = EPOCH + 1
        elif k == 5:
            case["config"][0] = 3
        elif k == 6:
            case["birk"][0][0] += case["birk"][0][1]
            case["birk"][0][1] = 0
        elif k == 7:
            case["H1s"][1][0] += 6
        elif k == 8:
            case["heff"][3][3] = -case["heff"][3][3]
        else:
            case["slots"].append(list(case["slots"][0]))
    return case


def mutant_report():
    total = 60
    killed = 0
    false_accepts = []
    for mid in range(total):
        ok, _reasons, _stats = verify(mutant_case(mid))
        if not ok:
            killed += 1
        else:
            false_accepts.append(mid)
    return {"mutants_total": total, "mutants_killed": killed,
            "false_accepts": false_accepts}


def cert_json(case):
    ok, _reasons, stats = verify(case)
    rep = mutant_report()
    out = dict(stats)
    out["mutants_total"] = rep["mutants_total"]
    out["mutants_killed"] = rep["mutants_killed"]
    out["false_accepts"] = len(rep["false_accepts"])
    out["status"] = "PASS" if ok and not rep["false_accepts"] else "FAIL"
    return out


def write_fixture(case, path):
    lines = ["HLDB1"]
    lines.append("config " + " ".join(str(v) for v in case["config"]))
    lines.append("header " + case["header"].hex())
    lines.append("slots %d" % len(case["slots"]))
    for s in case["slots"]:
        lines.append("slot " + " ".join(str(v) for v in s))
    for name in ("birk", "H0s", "H1s", "heff"):
        flat = [v for row in case[name] for v in row]
        lines.append(name + " " + " ".join(str(v) for v in flat))
    lines.append("gdn %d" % case["gdn_mode"])
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def read_fixture(path):
    with open(path, encoding="utf-8") as fh:
        toks = fh.read().split()
    pos = 0

    def nxt():
        nonlocal pos
        v = toks[pos]
        pos += 1
        return v

    if nxt() != "HLDB1":
        raise ValueError("bad fixture magic")
    if nxt() != "config":
        raise ValueError("bad fixture config")
    config = [int(nxt()) for _ in range(7)]
    if nxt() != "header":
        raise ValueError("bad fixture header")
    header = bytes.fromhex(nxt())
    if nxt() != "slots":
        raise ValueError("bad fixture slots")
    nslots = int(nxt())
    slots = []
    for _ in range(nslots):
        if nxt() != "slot":
            raise ValueError("bad fixture slot")
        slots.append([int(nxt()) for _ in range(6)])
    mats = {}
    for name in ("birk", "H0s", "H1s", "heff"):
        if nxt() != name:
            raise ValueError("bad fixture " + name)
        flat = [int(nxt()) for _ in range(16)]
        mats[name] = [flat[i * 4:(i + 1) * 4] for i in range(4)]
    if nxt() != "gdn":
        raise ValueError("bad fixture gdn")
    gdn_mode = int(nxt())
    return {"config": config, "header": header, "slots": slots,
            "birk": mats["birk"], "H0s": mats["H0s"], "H1s": mats["H1s"],
            "heff": mats["heff"], "gdn_mode": gdn_mode}


# --- matched ablation (exact rational, synthetic) ---

def _synthetic_weights():
    state = 176
    rows = []
    for _i in range(4):
        row = []
        for _j in range(4):
            state = (1103515245 * state + 12345) % (2 ** 31)
            row.append(Fraction((state % 49) - 24, 16))
        rows.append(row)
    return rows


W_TRUE = _synthetic_weights()
GRID = Fraction(1, 2)


def round_grid(x):
    scaled = x / GRID
    floor = scaled.numerator // scaled.denominator
    frac = scaled - floor
    if frac > Fraction(1, 2):
        q = floor + 1
    elif frac < Fraction(1, 2):
        q = floor
    else:
        q = floor if floor % 2 == 0 else floor + 1
    return q * GRID


def mat_inv(m):
    n = 4
    aug = [row[:] + [Fraction(1 if i == j else 0) for j in range(n)]
           for i, row in enumerate(m)]
    for col in range(n):
        piv = None
        for r in range(col, n):
            if aug[r][col] != 0:
                piv = r
                break
        if piv is None:
            return None
        aug[col], aug[piv] = aug[piv], aug[col]
        d = aug[col][col]
        aug[col] = [v / d for v in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0:
                f = aug[r][col]
                aug[r] = [v - f * w for v, w in zip(aug[r], aug[col])]
    return [row[n:] for row in aug]


def quantise(heff):
    if heff is None:
        return [[round_grid(v) for v in row] for row in W_TRUE]
    inv = mat_inv(heff)
    if inv is None:
        return None
    out = []
    for row in W_TRUE:
        work = row[:]
        qrow = [Fraction(0)] * 4
        for j in range(4):
            q = round_grid(work[j])
            qrow[j] = q
            err = work[j] - q
            for k in range(j + 1, 4):
                work[k] -= err * inv[j][k] / inv[j][j]
        out.append(qrow)
    return out


def sse_under(err, hmat):
    total = Fraction(0)
    for row in err:
        for i in range(4):
            for j in range(4):
                total += row[i] * hmat[i][j] * row[j]
    return total


def matmul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)]
            for i in range(4)]


def add_mat(a, b):
    return [[a[i][j] + b[i][j] for j in range(4)] for i in range(4)]


def sub_mat(a, b):
    return [[a[i][j] - b[i][j] for j in range(4)] for i in range(4)]


def birk_factor(mode):
    if mode == "clean":
        return [[Fraction(v, BIRK_DEN) for v in row] for row in birk_clean()]
    if mode == "raw":
        return [[Fraction(5, 4) * Fraction(v, BIRK_DEN) for v in row]
                for row in birk_clean()]
    if mode == "unscaled":
        # Entries rounded to a coarse 1/8 grid without renormalisation.
        # The clean entries already sit on that grid, so model the drift
        # as a 1/8 diagonal residue: row sums become 9/8, not 1.
        clean = birk_factor("clean")
        return [[v + (Fraction(1, 8) if i == j else Fraction(0))
                 for j, v in enumerate(row)] for i, row in enumerate(clean)]
    raise ValueError(mode)


def ablation_row(name, quant_mode, birk_mode, doorbell, gamma=GAMMA,
                 a=Fraction(1, 16)):
    # Quantiser Hessian: joint only when the doorbell keeps pass slots
    # untied; a stale (aliased) second pass calibrates against H0 twice.
    if quant_mode == "rtn":
        hq = None
    elif quant_mode == "joint":
        h_second = H1 if doorbell else H0
        if doorbell:
            hq = [[H0[i][j] + gamma * h_second[i][j]
                   + (a if i == j else Fraction(0)) for j in range(4)]
                  for i in range(4)]
        else:
            hq = [[(1 + gamma) * H0[i][j]
                   + (a if i == j else Fraction(0)) for j in range(4)]
                  for i in range(4)]
    elif quant_mode == "single":
        hq = [[H0[i][j] + (a if i == j else Fraction(0)) for j in range(4)]
              for i in range(4)]
    else:
        raise ValueError(quant_mode)
    q = quantise(hq)
    if q is None:
        return {"name": name, "status": "rejected_singular"}
    err = sub_mat(W_TRUE, q)
    frozen = sse_under(err, H0)
    bmat = birk_factor(birk_mode)
    err_roll = add_mat(err, matmul(bmat, err))
    if not doorbell:
        # A stale slot makes pass two re-read the pass-one error.
        err_roll = add_mat(err_roll, err)
    # Ground-truth second-pass covariance for every row. A stale slot
    # changes the calibration above, never the measurement here.
    rollout = sse_under(err_roll, H1)
    return {"name": name, "frozen_sse": str(frozen),
            "rollout_sse": str(rollout)}


def ablation():
    rows = [
        ablation_row("baseline_rtn_raw_aliased", "rtn", "raw", False),
        ablation_row("pcwsc_only", "joint", "raw", False),
        ablation_row("birkhoff_only", "rtn", "clean", False),
        ablation_row("doorbell_only", "rtn", "raw", True),
        ablation_row("single_pass_pcwsc", "single", "clean", True),
        ablation_row("full_braid", "joint", "clean", True),
        ablation_row("adv_overdamped_a16", "joint", "clean", True,
                     a=Fraction(16)),
        ablation_row("adv_negative_a", "joint", "clean", True,
                     a=Fraction(-2)),
        ablation_row("adv_unscaled_birkhoff", "joint", "unscaled", True),
        ablation_row("adv_aliased_kv", "joint", "clean", False),
    ]
    base = Fraction(rows[0]["rollout_sse"]) \
        if "rollout_sse" in rows[0] else None
    for row in rows:
        if base is not None and "rollout_sse" in row:
            gain = (1 - Fraction(row["rollout_sse"]) / base) * 100
            row["rollout_gain_pct_vs_baseline"] = str(gain)
    return rows


def main(argv):
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_verify = sub.add_parser("verify")
    p_verify.add_argument("fixture", nargs="?", default=None)
    p_emit = sub.add_parser("emit-fixture")
    p_emit.add_argument("fixture")
    sub.add_parser("ablation")
    sub.add_parser("mutants")
    args = parser.parse_args(argv)
    if args.cmd == "verify":
        case = read_fixture(args.fixture) if args.fixture else clean_case()
        out = cert_json(case)
        sys.stdout.write(json.dumps(out, sort_keys=True,
                                    separators=(",", ":")) + "\n")
        return 0 if out["status"] == "PASS" else 1
    if args.cmd == "emit-fixture":
        write_fixture(clean_case(), args.fixture)
        return 0
    if args.cmd == "ablation":
        sys.stdout.write(json.dumps({"ablation": ablation()},
                                    sort_keys=True,
                                    separators=(",", ":")) + "\n")
        return 0
    if args.cmd == "mutants":
        sys.stdout.write(json.dumps(mutant_report(), sort_keys=True,
                                    separators=(",", ":")) + "\n")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
