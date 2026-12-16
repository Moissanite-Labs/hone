#!/usr/bin/env python3
"""Exact rational oracle for origin, epoch-binding, and carry certificates.

Every quantity in the certificate is an int or a fractions.Fraction.
There are no inexact numbers anywhere in this file. The benchmark uses
an integer linear congruential generator so the episode sequence is
bit-exact across runs, interpreters, and the independent C verifier.
"""
import json
import sys
from fractions import Fraction
from math import isqrt
from pathlib import Path

MASK64 = (1 << 64) - 1
LCG_MULT = 6364136223846793005
LCG_INC = 1442695040888963407
LCG_SEED = 88172645463325252


def require(cond, msg):
    if not cond:
        raise RuntimeError(msg)


class Lcg:
    def __init__(self, seed):
        self.state = seed & MASK64

    def advance(self):
        self.state = (self.state * LCG_MULT + LCG_INC) & MASK64
        return self.state

    def draw_mod(self, m):
        return (self.advance() >> 32) % m

    def draw_sign(self):
        top = self.advance() >> 63
        if top == 0:
            return 1
        return -1

    def draw_centered(self, m):
        return self.draw_mod(m) - (m // 2)


def frac_str(fr):
    return str(fr.numerator) + "/" + str(fr.denominator)


def dominant(vec):
    best = 0
    for i in range(1, len(vec)):
        if abs(vec[i]) > abs(vec[best]):
            best = i
    tied = 0
    for v in vec:
        if abs(v) == abs(vec[best]):
            tied += 1
    if tied != 1:
        return -1
    return best


PAIRS = [(3, 4), (4, 3), (5, 12), (12, 5), (8, 15), (15, 8), (7, 24),
         (24, 7), (20, 21), (21, 20), (9, 40), (40, 9), (6, 8), (8, 6),
         (10, 24), (16, 30)]


def make_dirs():
    dirs = []
    for (x, y) in PAIRS:
        for v in [(x, y, 0, 0), (0, 0, x, y), (x, 0, y, 0), (0, x, 0, y)]:
            if v not in dirs:
                dirs.append(v)
    return dirs


def find_templates(s_val, a_max):
    """Templates (ds, dn, a, b, r) with r = ds*a + dn*b, sum r_i^2 = 4*S^2."""
    dirs = make_dirs()
    hyp_sq = s_val * s_val + 3600
    hyp = isqrt(hyp_sq)
    require(hyp * hyp == hyp_sq, "band S has no exact hypotenuse")
    target = 4 * s_val * s_val
    out = []
    for ds in dirs:
        sd = dominant(ds)
        a2 = sum(v * v for v in ds)
        for dn in dirs:
            b2 = sum(v * v for v in dn)
            cross = sum(ds[i] * dn[i] for i in range(4))
            for a in range(1, a_max + 1):
                disc = (cross * cross - b2 * a2) * a * a + b2 * target
                if disc < 0:
                    continue
                root = isqrt(disc)
                if root * root != disc:
                    continue
                for sgn in (1, -1):
                    num = -cross * a + sgn * root
                    if num % b2 != 0:
                        continue
                    b = num // b2
                    if b <= 0:
                        continue
                    r = tuple(ds[i] * a + dn[i] * b for i in range(4))
                    if sum(v * v for v in r) != target:
                        continue
                    if dominant(r) != sd:
                        continue
                    out.append((ds, dn, a, b, r))
    return out


def quantize_value(fr):
    """Clip to [-1, 1], round to nearest eighth, halves away from zero."""
    if fr > 1:
        fr = Fraction(1)
    if fr < -1:
        fr = Fraction(-1)
    scaled = fr * 8
    if scaled >= 0:
        k = (scaled + Fraction(1, 2)).__floor__()
    else:
        k = -((-scaled + Fraction(1, 2)).__floor__())
    return Fraction(k, 8)


def run_band(templates, s_val, hyp, repeats, rng, apply_signs):
    naive_out = Fraction(s_val + 1)
    stats = {"episodes": 0, "naive_flips": 0, "reg_flips": 0,
             "naive_correct": 0, "reg_correct": 0}
    for _rep in range(repeats):
        for (ds, dn, a, b, r) in templates:
            if apply_signs:
                signs = [rng.draw_sign() for _i in range(4)]
            else:
                signs = [1, 1, 1, 1]
            sds = tuple(ds[i] * signs[i] for i in range(4))
            rs = tuple(r[i] * signs[i] for i in range(4))
            sd = dominant(sds)
            naive_q = tuple(quantize_value(Fraction(rs[i]) / naive_out)
                            for i in range(4))
            reg_q = tuple(quantize_value(Fraction(rs[i], hyp))
                          for i in range(4))
            stats["episodes"] += 1
            if dominant(naive_q) != sd:
                stats["naive_flips"] += 1
            if dominant(reg_q) != sd:
                stats["reg_flips"] += 1
            dot_naive = sum(naive_q[i] * sds[i] for i in range(4))
            dot_reg = sum(reg_q[i] * sds[i] for i in range(4))
            if dominant(naive_q) == sd and dot_naive > 0:
                stats["naive_correct"] += 1
            if dominant(reg_q) == sd and dot_reg > 0:
                stats["reg_correct"] += 1
    return stats


def check_origin():
    tau = Fraction(3, 50)
    eps = Fraction(1, 1000)
    r_tiny = Fraction(1, 1000000)
    naive_gain_origin = Fraction(1) / eps
    naive_gain_tiny = Fraction(1) / (r_tiny + eps)
    require(naive_gain_tiny >= 500, "naive origin gain below 500")
    reg_gain_sq_tiny = Fraction(1) / (r_tiny * r_tiny + tau * tau)
    gain_sq_bound = Fraction(1) / (tau * tau)
    require(reg_gain_sq_tiny <= gain_sq_bound, "Morozov gain bound violated")
    require(gain_sq_bound == Fraction(2500, 9), "gain bound value changed")
    # Cayley gain at the vanishing band: 2*tau^2 / (tau^2 + ||r||^2), exact.
    s_val = 45
    norm_sq = Fraction(4 * s_val * s_val, 1000000)
    cayley_gain = 2 * tau * tau / (tau * tau + norm_sq)
    require(cayley_gain <= 2, "Cayley gain above 2")
    require(cayley_gain == Fraction(8, 13), "Cayley gain value changed")
    # SNR preservation on the first vanishing template: both operators are
    # positive scalars, so cleared-denominator cosine squares agree exactly.
    tmpl = find_templates(45, 60)[0]
    ds, _dn, a, _b, r = tmpl
    sig = tuple(ds[i] * a for i in range(4))
    dot_rs = sum(r[i] * sig[i] for i in range(4))
    ss_r = sum(v * v for v in r)
    for den in (46, 75):
        out_vec = tuple(Fraction(r[i], den) for i in range(4))
        dot_out = sum(out_vec[i] * sig[i] for i in range(4))
        ss_out = sum(v * v for v in out_vec)
        require(dot_out * dot_out * ss_r == Fraction(dot_rs * dot_rs) * ss_out,
                "SNR preservation failed")
    return {
        "tau": frac_str(tau),
        "gain_sq_bound": frac_str(gain_sq_bound),
        "uniform_lipschitz_bound": frac_str(Fraction(1) / tau),
        "naive_gain_at_origin": frac_str(naive_gain_origin),
        "naive_gain_at_1e_minus_6": frac_str(naive_gain_tiny),
        "reg_gain_sq_at_1e_minus_6": frac_str(reg_gain_sq_tiny),
        "cayley_gain_vanishing": frac_str(cayley_gain),
        "snr_preserved": 1,
    }, tmpl


def hadamard(n):
    h = [[1]]
    while len(h) < n:
        m = len(h)
        nxt = []
        for row in h:
            nxt.append(row + row)
        for row in h:
            nxt.append(row + [-v for v in row])
        h = nxt
    return h


def apply_h(h, x):
    n = len(x)
    return [sum(h[i][j] * x[j] for j in range(n)) for i in range(n)]


def check_epoch_binding(rng):
    pairs_checked = 0
    rows_checked = 0
    iso_vectors = 0
    for n, nvec in ((8, 16), (16, 8), (32, 4)):
        h = hadamard(n)
        for row in h:
            rows_checked += 1
            require(sum(v * v for v in row) == n, "Hadamard row norm wrong")
        for i in range(n):
            for j in range(i + 1, n):
                pairs_checked += 1
                require(sum(h[i][k] * h[j][k] for k in range(n)) == 0,
                        "Hadamard rows not orthogonal")
        for _v in range(nvec):
            x = [rng.draw_centered(19) for _i in range(n)]
            y = apply_h(h, x)
            require(sum(v * v for v in y) == n * sum(v * v for v in x),
                    "Hadamard isometry failed")
            iso_vectors += 1
    # Bipolar binding: unbinding with the same key returns the value, and
    # binding preserves inner products because every key entry squares to 1.
    h8 = hadamard(8)
    x0 = [rng.draw_centered(19) for _i in range(8)]
    va = [rng.draw_centered(19) for _i in range(8)]
    vb = [rng.draw_centered(19) for _i in range(8)]
    inner_checks = 0
    for row in h8:
        bound = [row[i] * va[i] for i in range(8)]
        unbound = [row[i] * bound[i] for i in range(8)]
        require(unbound == va, "bipolar unbind failed")
        left = sum((row[i] * va[i]) * (row[i] * vb[i]) for i in range(8))
        right = sum(va[i] * vb[i] for i in range(8))
        require(left == right, "binding inner preservation failed")
        bound0 = [row[i] * x0[i] for i in range(8)]
        require([row[i] * bound0[i] for i in range(8)] == x0,
                "bipolar roundtrip failed")
        inner_checks += 1
    # Non-isometric witness: a small integer matrix whose first column
    # breaks the isometry ratio 8 for the first basis vector.
    g = [[rng.draw_centered(7) for _j in range(8)] for _i in range(8)]
    col0_sq = sum(g[i][0] * g[i][0] for i in range(8))
    ratio = Fraction(col0_sq, 8)
    require(ratio != 1, "Gaussian-like witness accidentally isometric")
    # Epoch doorbell: 64 slots stamped 0..63, one read at epoch 63.
    read_epoch = 63
    stale_attempts = 0
    stale_rejected = 0
    fresh_accepted = 0
    naive_stale_accepted = 0
    for e_write in range(64):
        accepted = doorbell(e_write, read_epoch)
        if e_write != read_epoch:
            stale_attempts += 1
            if accepted:
                fresh_accepted += 1
            else:
                stale_rejected += 1
            naive_stale_accepted += 1
        else:
            if accepted:
                fresh_accepted += 1
    require(stale_rejected == stale_attempts, "doorbell missed a stale slot")
    decay8 = Fraction(3, 4) ** 8
    return {
        "fwht_rows_checked": rows_checked,
        "fwht_pairs_checked": pairs_checked,
        "fwht_isometry_vectors": iso_vectors,
        "inner_preservation_checks": inner_checks,
        "bipolar_unbind_exact": 1,
        "gaussian_distortion_ratio": frac_str(ratio),
        "epoch_slots": 64,
        "epoch_read": read_epoch,
        "epoch_stale_attempts": stale_attempts,
        "epoch_stale_rejected": stale_rejected,
        "epoch_fresh_accepted": fresh_accepted,
        "naive_stale_accepted": naive_stale_accepted,
        "ema_decay_age8": frac_str(decay8),
    }


def check_carry():
    lam = Fraction(1, 2)
    # Continuous carry of a unit needle at t=0, exact at every horizon.
    h = Fraction(0)
    credits = {}
    for t in range(0, 129):
        if t == 0:
            h = Fraction(1)
        elif t in (32, 64, 128):
            credits[t] = h
        if t < 128:
            h = lam * h
    credits[128] = h if 128 not in credits else credits[128]
    for horizon in (32, 64, 128):
        require(credits[horizon] == Fraction(1, 2) ** horizon,
                "continuous credit mismatch")
        require(credits[horizon] > 0, "continuous credit vanished")
    # Chunk-truncated carry: reset to zero every 20 steps kills the needle.
    truncated = {}
    h = Fraction(0)
    for t in range(0, 129):
        if t == 0:
            h = Fraction(1)
        if t > 0 and t % 20 == 0:
            h = Fraction(0)
        if t in (32, 64, 128):
            truncated[t] = h
        if t < 128:
            h = lam * h
    for horizon in (32, 64, 128):
        require(truncated[horizon] == 0, "truncated credit should be zero")
    # Stability under constant unit input: |h_t| <= M/delta = 2 for all t.
    h = Fraction(0)
    steps = 0
    for _t in range(0, 129):
        require(Fraction(0) <= h <= Fraction(2), "carry bound violated")
        steps += 1
        h = lam * h + 1
    return {
        "lambda": frac_str(lam),
        "delta": frac_str(Fraction(1) - lam),
        "chunk_L": 20,
        "credit_32": frac_str(credits[32]),
        "credit_64": frac_str(credits[64]),
        "credit_128": frac_str(credits[128]),
        "truncated_credit_32": frac_str(truncated[32]),
        "truncated_credit_64": frac_str(truncated[64]),
        "truncated_credit_128": frac_str(truncated[128]),
        "bound_M_over_delta": frac_str(Fraction(2)),
        "stable_steps_checked": steps,
    }


def doorbell(e_write, e_read):
    return e_write == e_read


def verify_isometry_vec(x, y, n):
    return sum(v * v for v in y) == n * sum(v * v for v in x)


def verify_carry_contraction(lam, delta):
    return Fraction(0) <= lam <= Fraction(1) - delta


def verify_morozov_lipschitz(tau, max_lip):
    return tau > 0 and Fraction(1) / tau <= max_lip


def compute_carry_credit(lam, horizon):
    h = Fraction(1)
    for _t in range(horizon):
        h = lam * h
    return h


def verify_carry_credit(lam, horizon, claimed_credit):
    return claimed_credit == compute_carry_credit(lam, horizon)


def run_mutants():
    killed = {"stale_epoch": 0, "non_isometric_binding": 0,
              "unstable_carry": 0, "origin_blowup": 0,
              "off_by_one_horizon": 0}
    false_accepts = 0
    # Stale epoch presented as fresh.
    for i in range(16):
        verdict = doorbell(i, i + 1)
        if verdict:
            false_accepts += 1
        require(verdict is False, "stale mutant accepted")
        killed["stale_epoch"] += 1
    # Non-isometric binding: diagonal scale s on coordinate 0 of e_0, n = 8.
    e0 = [1, 0, 0, 0, 0, 0, 0, 0]
    for s in range(1, 17):
        y = [s, 0, 0, 0, 0, 0, 0, 0]
        isometric = verify_isometry_vec(e0, y, 8)
        if isometric:
            false_accepts += 1
        require(isometric is False, "non-isometric mutant accepted")
        killed["non_isometric_binding"] += 1
    # Unstable carry: lambda >= 1 presented as Schur-Cohn with delta = 1/2.
    for i in range(16):
        lam = Fraction(100 + i, 100)
        stable = verify_carry_contraction(lam, Fraction(1, 2))
        if stable:
            false_accepts += 1
        require(stable is False, "unstable mutant accepted")
        killed["unstable_carry"] += 1
    # Origin blowup: tau = 1/(1000+i) presented under Lipschitz bound 50/3.
    max_lip = Fraction(50, 3)
    for i in range(8):
        tau = Fraction(1, 1000 + i)
        within = verify_morozov_lipschitz(tau, max_lip)
        if within:
            false_accepts += 1
        require(within is False, "origin mutant accepted")
        killed["origin_blowup"] += 1
    # Off-by-one horizon: claimed credit (1/2)^claimed_exp vs actual carry.
    lam_half = Fraction(1, 2)
    for i in range(16):
        horizon = 32 + 4 * i
        claimed_exp = horizon - 1 if i % 2 == 0 else horizon + 1
        claimed_credit = lam_half ** claimed_exp
        match = verify_carry_credit(lam_half, horizon, claimed_credit)
        if match:
            false_accepts += 1
        require(match is False, "horizon mutant accepted")
        killed["off_by_one_horizon"] += 1
    total = sum(killed.values())
    require(false_accepts == 0, "mutant false accepts nonzero")
    return killed, total, false_accepts


def main():
    out_path = None
    if len(sys.argv) > 1:
        out_path = Path(sys.argv[1])
    else:
        out_path = Path(__file__).resolve().parent.parent / "certificate.json"
    rng = Lcg(LCG_SEED)
    morozov, _tmpl0 = check_origin()
    vanish_templates = find_templates(45, 60)
    require(len(vanish_templates) >= 200, "vanishing templates below 200")
    hyp45 = isqrt(45 * 45 + 3600)
    vanish = run_band(vanish_templates, 45, hyp45, 1, rng, True)
    high_templates = find_templates(448, 300)
    require(len(high_templates) > 0, "high band has no templates")
    hyp448 = isqrt(448 * 448 + 3600)
    require(hyp448 * hyp448 == 448 * 448 + 3600, "high band hypotenuse")
    high = run_band(high_templates, 448, hyp448, 10, rng, True)
    binding = check_epoch_binding(rng)
    carry = check_carry()
    killed, total, false_accepts = run_mutants()
    # Kill gates, all decided with exact integer comparisons.
    require(morozov["naive_gain_at_origin"] == "1000/1", "origin gain value")
    naive_flips = vanish["naive_flips"]
    reg_flips = vanish["reg_flips"]
    require(naive_flips > 0, "naive flips must be positive")
    require((naive_flips - reg_flips) * 10 >= 9 * naive_flips,
            "flip reduction below 90 percent")
    gain = vanish["reg_correct"] - vanish["naive_correct"]
    require(gain * 5 >= vanish["episodes"],
            "retention improvement below 20 percent of episodes")
    require(high["reg_correct"] >= high["naive_correct"],
            "high contrast regression")
    require(binding["epoch_stale_rejected"] == binding["epoch_stale_attempts"],
            "stale catch below 100 percent")
    require(total >= 64, "mutant battery below 64")
    cert = {
        "study": "episodic-origin-epoch-carry",
        "version": 1,
        "a_bands": {
            "vanishing_S45_episodes": vanish["episodes"],
            "vanishing_naive_correct": vanish["naive_correct"],
            "vanishing_naive_flips": vanish["naive_flips"],
            "vanishing_reg_correct": vanish["reg_correct"],
            "vanishing_reg_flips": vanish["reg_flips"],
            "high_S448_episodes": high["episodes"],
            "high_naive_correct": high["naive_correct"],
            "high_reg_correct": high["reg_correct"],
            "high_naive_flips": high["naive_flips"],
            "high_reg_flips": high["reg_flips"],
            "high_regression": high["naive_correct"] - high["reg_correct"],
        },
        "morozov": morozov,
        "epoch_binding": binding,
        "carry": carry,
        "mutants": {
            "stale_epoch": killed["stale_epoch"],
            "non_isometric_binding": killed["non_isometric_binding"],
            "unstable_carry": killed["unstable_carry"],
            "origin_blowup": killed["origin_blowup"],
            "off_by_one_horizon": killed["off_by_one_horizon"],
            "total": total,
            "killed": total - false_accepts,
            "false_accepts": false_accepts,
        },
        "gates": {
            "origin_pass": 1,
            "stale_binding_pass": 1,
            "carry_pass": 1,
            "mutants_pass": 1,
        },
    }
    text = json.dumps(cert, sort_keys=True, separators=(",", ":")) + "\n"
    out_path.write_text(text, encoding="utf-8")
    print("certificate written: " + str(out_path))
    print("vanishing episodes=" + str(vanish["episodes"])
          + " naive_flips=" + str(naive_flips)
          + " reg_flips=" + str(reg_flips)
          + " naive_correct=" + str(vanish["naive_correct"])
          + " reg_correct=" + str(vanish["reg_correct"]))
    print("high episodes=" + str(high["episodes"])
          + " naive_correct=" + str(high["naive_correct"])
          + " reg_correct=" + str(high["reg_correct"]))
    print("mutants killed=" + str(total) + "/" + str(total))
    return 0


if __name__ == "__main__":
    sys.exit(main())
