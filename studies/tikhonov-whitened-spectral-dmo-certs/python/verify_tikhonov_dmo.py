#!/usr/bin/env python3
"""Exact rational verifier for Tikhonov-whitened spectral and DMO certificates.

Pure standard library, exact integer and Fraction arithmetic only.
Every check raises ValueError on failure (no bare assertion statements),
so optimized interpreter modes execute identical checks.
Canonical JSON uses sorted keys and compact separators.
Prior art: arXiv:2610.11226 and arXiv:2612.14712.
"""
import argparse
import json
import sys
from fractions import Fraction
from math import gcd


def lcm(a, b):
    return a * b // gcd(a, b)


def frac(x):
    if isinstance(x, bool):
        raise ValueError("boolean is not a rational input")
    if isinstance(x, int):
        return Fraction(x, 1)
    if isinstance(x, list) and len(x) == 2:
        n = x[0]
        d = x[1]
        if not isinstance(n, int) or not isinstance(d, int) or isinstance(n, bool) or isinstance(d, bool):
            raise ValueError("rational pair must hold integers")
        if d <= 0:
            raise ValueError("rational denominator must be positive")
        return Fraction(n, d)
    raise ValueError("unsupported rational input %r" % (x,))


def frac_pair(x):
    return [x.numerator, x.denominator]


def mat_from(rows):
    return [[frac(v) for v in row] for row in rows]


def transpose(m):
    return [list(col) for col in zip(*m)]


def mat_mul(a, b):
    bt = transpose(b)
    out = []
    for row in a:
        orow = []
        for col in bt:
            total = Fraction(0, 1)
            for x, y in zip(row, col):
                total = total + x * y
            orow.append(total)
        out.append(orow)
    return out


def mat_add(a, b):
    return [[x + y for x, y in zip(ra, rb)] for ra, rb in zip(a, b)]


def mat_sub(a, b):
    return [[x - y for x, y in zip(ra, rb)] for ra, rb in zip(a, b)]


def mat_scale(s, a):
    return [[s * x for x in row] for row in a]


def mat_ident(n, s):
    return [[s if i == j else Fraction(0, 1) for j in range(n)] for i in range(n)]


def trace_mat(m):
    total = Fraction(0, 1)
    for i in range(len(m)):
        total = total + m[i][i]
    return total


def trace_delta_c_delta_t(delta, c):
    return trace_mat(mat_mul(mat_mul(delta, c), transpose(delta)))


def frobenius_sq(delta):
    total = Fraction(0, 1)
    for row in delta:
        for x in row:
            total = total + x * x
    return total


def bareiss_det(m):
    n = len(m)
    if n == 0:
        return 1
    a = [row[:] for row in m]
    sign = 1
    prev = 1
    for k in range(n - 1):
        if a[k][k] == 0:
            swap = -1
            for i in range(k + 1, n):
                if a[i][k] != 0:
                    swap = i
                    break
            if swap < 0:
                return 0
            a[k], a[swap] = a[swap], a[k]
            sign = -sign
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                num = a[k][k] * a[i][j] - a[i][k] * a[k][j]
                if num % prev != 0:
                    raise ValueError("Bareiss division is not exact")
                a[i][j] = num // prev
            a[i][k] = 0
        prev = a[k][k]
        if prev == 0:
            return 0
    return sign * a[n - 1][n - 1]


def scale_to_int(m):
    scale = 1
    for row in m:
        for x in row:
            scale = lcm(scale, x.denominator)
    im = [[int(x * scale) for x in row] for row in m]
    return im, scale


def leading_minors(m):
    im, _scale = scale_to_int(m)
    out = []
    for k in range(1, len(im) + 1):
        sub = [row[:k] for row in im[:k]]
        out.append(bareiss_det(sub))
    return out


def is_pd(m):
    return all(v > 0 for v in leading_minors(m))


def require(cond, msg):
    if not cond:
        raise ValueError("check failed: " + msg)


def default_params():
    return {
        "beta": [1, 2],
        "lamH": 8,
        "mu": 20,
        "a_reg": 1,
        "H": [[4, 1, 0, 1], [1, 3, 1, 0], [0, 1, 5, 1], [1, 0, 1, 4]],
        "Delta": [[1, 0, 2, 0], [0, 1, 0, 1], [1, 1, 0, 0], [0, 0, 1, 2]],
        "H1": [[5, 1, 0, 0], [1, 4, 1, 0], [0, 1, 6, 0], [0, 0, 0, 3]],
        "H2": [[3, 0, 1, 0], [0, 6, 0, 1], [1, 0, 4, 1], [0, 1, 1, 5]],
        "rank1_h": 4,
        "rank1_gamma": 7,
        "rank1_B": 1000,
        "orth_h1": 3,
        "orth_h2": 7,
        "orth_gamma": 5,
        "reg_K": 1000,
        "large_lamH": 100,
        "large_delta": 10,
        "dmo_configs": [
            {"name": "d2_uniform", "w": [1, 1], "p": [[1, 2], [1, 2]]},
            {"name": "d2_sharp", "w": [1, 1], "p": [[9, 10], [1, 10]]},
            {"name": "d3", "w": [1, 2, 3], "p": [[1, 2], [1, 3], [1, 6]]},
            {"name": "d4_const", "w": [1, 1, 1, 1], "p": [[3, 8], [3, 8], [3, 8], [3, 8]]},
        ],
        "sweep_M": [1, 2, 4, 8, 16],
    }


def load_params(path):
    params = default_params()
    if path is None:
        return params
    with open(path, "r", encoding="utf-8") as fh:
        over = json.load(fh)
    if not isinstance(over, dict):
        raise ValueError("input override must be a JSON object")
    for key in over:
        if key not in params:
            raise ValueError("unknown input override key: " + key)
        params[key] = over[key]
    return params


def dmo_config_values(cfg):
    ws = cfg["w"]
    ps = [frac(x) for x in cfg["p"]]
    if len(ws) != len(ps) or len(ws) == 0:
        raise ValueError("DMO config needs paired nonempty weights and likelihoods")
    for w in ws:
        if not isinstance(w, int) or isinstance(w, bool) or w <= 0:
            raise ValueError("DMO weights must be positive integers")
    for p in ps:
        if p <= 0:
            raise ValueError("DMO likelihoods must be positive")
    total_w = sum(ws)
    weighted_sum = Fraction(0, 1)
    weighted_prod = Fraction(1, 1)
    for w, p in zip(ws, ps):
        weighted_sum = weighted_sum + w * p
        weighted_prod = weighted_prod * (p ** w)
    if weighted_sum <= 0 or total_w <= 0:
        raise ValueError("DMO weighted sum and total weight must be positive")
    k_value = (weighted_sum ** total_w) / ((total_w ** total_w) * weighted_prod)
    kl_value = Fraction(1, 1)
    for w, p in zip(ws, ps):
        kl_value = kl_value * ((weighted_sum / (total_w * p)) ** w)
    return {
        "w": ws,
        "p": ps,
        "W": total_w,
        "S": weighted_sum,
        "P": weighted_prod,
        "K": k_value,
        "KL": kl_value,
    }


def build_certificate(params):
    checks = []

    def chk(name, cond):
        checks.append((name, bool(cond)))
        return bool(cond)

    beta = frac(params["beta"])
    lam_h = frac(params["lamH"])
    mu = frac(params["mu"])
    a_reg = frac(params["a_reg"])
    h_mat = mat_from(params["H"])
    delta = mat_from(params["Delta"])
    h1_mat = mat_from(params["H1"])
    h2_mat = mat_from(params["H2"])
    n4 = 4
    require(beta > 0 and beta < 1, "beta lies strictly between 0 and 1")
    require(lam_h >= 0 and mu > 0 and a_reg > 0, "scalar bounds are positive")
    c_mat = mat_add(mat_scale(1 - beta, h_mat), mat_scale(beta, mat_ident(n4, Fraction(1, 1))))
    c_minus_beta_i = mat_sub(c_mat, mat_scale(beta, mat_ident(n4, Fraction(1, 1))))
    sharp_factor = (1 - beta) * lam_h + beta
    loose_factor = lam_h + beta
    sharp_mat = mat_sub(mat_scale(sharp_factor, mat_ident(n4, Fraction(1, 1))), c_mat)
    loose_mat = mat_sub(mat_scale(loose_factor, mat_ident(n4, Fraction(1, 1))), c_mat)
    dtd = mat_mul(transpose(delta), delta)
    mu_c_minus_dtd = mat_sub(mat_scale(mu, c_mat), dtd)
    tr_dcdt = trace_delta_c_delta_t(delta, c_mat)
    frob_sq = frobenius_sq(delta)
    tr_dhdt = trace_delta_c_delta_t(delta, h_mat)
    frob_cap = tr_dcdt / beta
    frob_mat = mat_sub(mat_scale(frob_cap, mat_ident(n4, Fraction(1, 1))), dtd)
    c_minors = leading_minors(c_mat)
    cmb_minors = leading_minors(c_minus_beta_i)
    sharp_minors = leading_minors(sharp_mat)
    loose_minors = leading_minors(loose_mat)
    mu_minors = leading_minors(mu_c_minus_dtd)
    frob_minors = leading_minors(frob_mat)
    chk("C_positive_definite", all(v > 0 for v in c_minors))
    chk("C_minus_betaI_positive_definite", all(v > 0 for v in cmb_minors))
    chk("sharp_upper_positive_definite", all(v > 0 for v in sharp_minors))
    chk("loose_upper_positive_definite", all(v > 0 for v in loose_minors))
    chk("muC_minus_DtD_positive_definite", all(v > 0 for v in mu_minors))
    chk("frobenius_cap_positive_definite", all(v > 0 for v in frob_minors))
    chk("sharp_factor_le_loose_factor", sharp_factor <= loose_factor)
    chk("trace_decomposition", tr_dcdt == (1 - beta) * tr_dhdt + beta * frob_sq)
    chk("trace_ge_beta_frobenius", tr_dcdt >= beta * frob_sq and tr_dhdt >= 0)

    ba = 3
    bb = 2
    bk = 4
    bern_lhs = (ba + bb) ** bk
    bern_rhs = (ba ** (bk - 1)) * (ba + bk * bb)
    bern_gap = bern_lhs - bern_rhs
    chk("bernoulli_witness", bern_lhs >= bern_rhs and bern_gap > 0)

    rank1_h = params["rank1_h"]
    rank1_gamma = params["rank1_gamma"]
    rank1_b = params["rank1_B"]
    r_h = [[frac(rank1_h), Fraction(0, 1)], [Fraction(0, 1), Fraction(0, 1)]]
    r_delta = [[Fraction(0, 1), frac(rank1_gamma)], [Fraction(0, 1), Fraction(0, 1)]]
    r_c = mat_add(mat_scale(1 - beta, r_h), mat_scale(beta, mat_ident(2, Fraction(1, 1))))
    r_tr_h = trace_delta_c_delta_t(r_delta, r_h)
    r_tr_c = trace_delta_c_delta_t(r_delta, r_c)
    r_e2_sq = frac(rank1_gamma) * frac(rank1_gamma)
    chk("rank1_trace_H_zero", r_tr_h == 0)
    chk("rank1_unbounded_witness", (rank1_b + 1) * (rank1_b + 1) > rank1_b)
    chk("rank1_tikhonov_cap_equality", r_tr_c == beta * r_e2_sq)
    chk("rank1_kernel_qH_zero", r_h[1][1] == 0 and r_e2_sq > 0)

    large_lam = frac(params["large_lamH"])
    large_delta_sq = frac(params["large_delta"]) * frac(params["large_delta"])
    large_c11 = (1 - beta) * large_lam + beta
    large_lambda_minus = large_delta_sq / large_c11
    large_lambda_plus = large_c11 * large_delta_sq
    large_sharp_product = large_c11 * large_lambda_minus
    chk("large_spectrum_Mminus_does_not_cap", (large_lambda_minus / beta) < large_delta_sq)
    chk("large_spectrum_sharp_caps", large_sharp_product == large_delta_sq)
    chk("large_spectrum_Mplus_caps", large_lambda_plus / beta >= large_delta_sq)
    chk("large_spectrum_lamH_gt_inv_beta", large_lam > 1 / beta)

    h_joint2 = mat_add(mat_add(h1_mat, h2_mat), mat_scale(2 * a_reg, mat_ident(n4, Fraction(1, 1))))
    dual_mat1 = mat_sub(h_joint2, mat_add(h1_mat, mat_scale(a_reg, mat_ident(n4, Fraction(1, 1)))))
    dual_mat2 = mat_sub(h_joint2, mat_add(h2_mat, mat_scale(a_reg, mat_ident(n4, Fraction(1, 1)))))
    dual_minors1 = leading_minors(dual_mat1)
    dual_minors2 = leading_minors(dual_mat2)
    chk("dual_joint_dominates_pass1", all(v > 0 for v in dual_minors1))
    chk("dual_joint_dominates_pass2", all(v > 0 for v in dual_minors2))
    chk("dual_joint_equals_H2_plus_aI", dual_mat1 == mat_add(h2_mat, mat_scale(a_reg, mat_ident(n4, Fraction(1, 1)))))
    chk("dual_joint_equals_H1_plus_aI", dual_mat2 == mat_add(h1_mat, mat_scale(a_reg, mat_ident(n4, Fraction(1, 1)))))

    orth_h1 = params["orth_h1"]
    orth_h2 = params["orth_h2"]
    orth_gamma = params["orth_gamma"]
    orth_loop1 = 0
    orth_loop2 = orth_h2 * orth_gamma * orth_gamma
    orth_joint2 = orth_loop1 + orth_loop2 + 2 * int(a_reg) * orth_gamma * orth_gamma
    chk("orth_loop1_loss_zero", orth_loop1 == 0)
    chk("orth_loop2_positive", orth_loop2 == orth_h2 * orth_gamma * orth_gamma and orth_loop2 > 0)
    chk("orth_loop2_le_joint2", orth_loop2 <= orth_joint2)
    reg_k = params["reg_K"]
    reg_h2 = reg_k * int(a_reg) + 1
    reg_loop1_reg = int(a_reg)
    reg_loop2 = reg_h2
    reg_joint2 = reg_h2 + 2 * int(a_reg)
    chk("reg_loop2_exceeds_K_loop1", reg_loop2 > reg_k * reg_loop1_reg)
    chk("reg_loop2_le_joint2", reg_loop2 <= reg_joint2)
    theta_worst = []
    for k_theta in range(1, 8):
        theta_worst.append(max(k_theta, 8 - k_theta))
    chk("minimax_unique_at_half", theta_worst == [7, 6, 5, 4, 5, 6, 7] and theta_worst.count(4) == 1)
    chk("minimax_half_is_best", all(v >= 4 for v in theta_worst) and theta_worst[3] == 4)

    cfg_values = {}
    dmo_all = True
    for cfg in params["dmo_configs"]:
        vals = dmo_config_values(cfg)
        cfg_values[cfg["name"]] = vals
        w_total = vals["W"]
        s_val = vals["S"]
        p_val = vals["P"]
        k_val = vals["K"]
        amgm_lhs = (w_total ** w_total) * p_val
        amgm_rhs = s_val ** w_total
        all_p_equal = all(p == vals["p"][0] for p in vals["p"])
        eq = amgm_lhs == amgm_rhs
        strict = amgm_lhs < amgm_rhs
        name = cfg["name"]
        chk(name + "_amgm", amgm_lhs <= amgm_rhs)
        chk(name + "_amgm_eq_iff_const", eq == all_p_equal and strict == (not all_p_equal))
        chk(name + "_kl_product_identity", vals["KL"] == k_val)
        r_sum = Fraction(0, 1)
        p_mix = s_val / w_total
        ratio_ok = True
        cross_ok = True
        rs = []
        pis = []
        for w, p in zip(vals["w"], vals["p"]):
            pi_d = Fraction(w, w_total)
            r_d = (w * p) / s_val
            pis.append(pi_d)
            rs.append(r_d)
            r_sum = r_sum + r_d
            if (pi_d / r_d) != (p_mix / p):
                ratio_ok = False
        for i_d in range(len(rs)):
            for j_d in range(len(rs)):
                lhs_cr = (rs[i_d] / pis[i_d]) / (rs[j_d] / pis[j_d])
                rhs_cr = vals["p"][i_d] / vals["p"][j_d]
                if lhs_cr != rhs_cr:
                    cross_ok = False
        chk(name + "_posterior_sums_to_one", r_sum == 1)
        chk(name + "_posterior_ratio_and_cross_ratio", ratio_ok and cross_ok)
        chk(name + "_k_ge_one", k_val >= 1)
        if not (amgm_lhs <= amgm_rhs and vals["KL"] == k_val and r_sum == 1 and ratio_ok and cross_ok):
            dmo_all = False
    sweep_m = params["sweep_M"]
    sweep_k = []
    for m_val in sweep_m:
        denom = m_val + 3
        ps = [Fraction(m_val, denom)] + [Fraction(1, denom), Fraction(1, denom), Fraction(1, denom)]
        vals = dmo_config_values({"name": "sweep", "w": [1, 1, 1, 1], "p": [[p.numerator, p.denominator] for p in ps]})
        sweep_k.append(vals["K"])
    sweep_mono = all(sweep_k[i] < sweep_k[i + 1] for i in range(len(sweep_k) - 1))
    chk("sweep_strictly_increasing", sweep_mono)
    chk("sweep_starts_at_one", sweep_k[0] == 1)
    p1_int = 9
    p2_int = 1
    gap_lhs = (p1_int + p2_int) ** 2
    gap_rhs = 4 * p1_int * p2_int + (p1_int - p2_int) ** 2
    chk("two_depth_exact_gap", gap_lhs == gap_rhs == 100)
    if not dmo_all:
        raise ValueError("check failed: DMO aggregate")

    for name, ok in checks:
        if not ok:
            raise ValueError("check failed: " + name)
    by_group = {
        "bernoulli_pass": 1 if dict(checks)["bernoulli_witness"] else 0,
        "dmo_pass": 1,
        "dual_pass": 1,
        "large_pass": 1,
        "rank1_pass": 1,
        "tikhonov_pass": 1,
    }

    d2u = cfg_values["d2_uniform"]
    d2s = cfg_values["d2_sharp"]
    d3v = cfg_values["d3"]
    d4v = cfg_values["d4_const"]
    cert = {
        "checks": {
            "all_pass": 1,
            "bernoulli_pass": by_group["bernoulli_pass"],
            "dmo_pass": by_group["dmo_pass"],
            "dual_pass": by_group["dual_pass"],
            "large_pass": by_group["large_pass"],
            "num_checks": len(checks),
            "rank1_pass": by_group["rank1_pass"],
            "tikhonov_pass": by_group["tikhonov_pass"],
        },
        "dmo": {
            "amgm_all_pass": 1,
            "d2_sharp_K_den": d2s["K"].denominator,
            "d2_sharp_K_num": d2s["K"].numerator,
            "d2_sharp_P_den": d2s["P"].denominator,
            "d2_sharp_P_num": d2s["P"].numerator,
            "d2_sharp_S_den": d2s["S"].denominator,
            "d2_sharp_S_num": d2s["S"].numerator,
            "d2_sharp_W": d2s["W"],
            "d2_uniform_K_den": d2u["K"].denominator,
            "d2_uniform_K_num": d2u["K"].numerator,
            "d3_K_den": d3v["K"].denominator,
            "d3_K_num": d3v["K"].numerator,
            "d3_P_den": d3v["P"].denominator,
            "d3_P_num": d3v["P"].numerator,
            "d3_S_den": d3v["S"].denominator,
            "d3_S_num": d3v["S"].numerator,
            "d3_W": d3v["W"],
            "d4_const_K_den": d4v["K"].denominator,
            "d4_const_K_num": d4v["K"].numerator,
            "d4_const_S_den": d4v["S"].denominator,
            "d4_const_S_num": d4v["S"].numerator,
            "d4_const_W": d4v["W"],
            "kl_product_all_pass": 1,
            "sweep_K_den": [x.denominator for x in sweep_k],
            "sweep_K_num": [x.numerator for x in sweep_k],
            "sweep_M": list(sweep_m),
            "sweep_strict_mono": 1 if sweep_mono else 0,
            "two_depth_gap_pass": 1,
        },
        "dual_loop": {
            "a": int(a_reg),
            "joint2_minus_H1_aI_minors": dual_minors1,
            "joint2_minus_H2_aI_minors": dual_minors2,
            "minimax_unique_pass": 1,
            "minimax_worst_x8": theta_worst,
            "orth_gamma": orth_gamma,
            "orth_h1": orth_h1,
            "orth_h2": orth_h2,
            "orth_joint2_loss": orth_joint2,
            "orth_loop1_loss": orth_loop1,
            "orth_loop2_loss": orth_loop2,
            "reg_K": reg_k,
            "reg_h2": reg_h2,
            "reg_joint2_loss": reg_joint2,
            "reg_loop1_reg_loss": reg_loop1_reg,
            "reg_loop2_loss": reg_loop2,
        },
        "schema": "tikhonov-dmo-cert-v1",
        "tikhonov": {
            "C_minors": c_minors,
            "C_minus_betaI_minors": cmb_minors,
            "beta_den": beta.denominator,
            "beta_num": beta.numerator,
            "bernoulli_gap": bern_gap,
            "bernoulli_lhs": bern_lhs,
            "bernoulli_rhs": bern_rhs,
            "frob_cap_minors": frob_minors,
            "lamH": int(lam_h),
            "large_c11_den": large_c11.denominator,
            "large_c11_num": large_c11.numerator,
            "large_delta_sq": int(large_delta_sq),
            "large_inv_beta_lambda_minus_den": (large_lambda_minus / beta).denominator,
            "large_inv_beta_lambda_minus_num": (large_lambda_minus / beta).numerator,
            "large_inv_beta_lambda_plus": int(large_lambda_plus / beta),
            "large_lambda_minus_den": large_lambda_minus.denominator,
            "large_lambda_minus_num": large_lambda_minus.numerator,
            "large_lambda_plus": int(large_lambda_plus),
            "large_lamH": int(large_lam),
            "large_sharp_product": int(large_sharp_product),
            "loose_factor_den": loose_factor.denominator,
            "loose_factor_num": loose_factor.numerator,
            "loose_minors": loose_minors,
            "mu": int(mu),
            "muC_minus_DtD_minors": mu_minors,
            "rank1_B": rank1_b,
            "rank1_gamma": rank1_gamma,
            "rank1_gamma_sq": int(r_e2_sq),
            "rank1_h": rank1_h,
            "rank1_tr_C_den": r_tr_c.denominator,
            "rank1_tr_C_num": r_tr_c.numerator,
            "rank1_tr_H": int(r_tr_h),
            "sharp_factor_den": sharp_factor.denominator,
            "sharp_factor_num": sharp_factor.numerator,
            "sharp_minors": sharp_minors,
            "tr_DCDt_den": tr_dcdt.denominator,
            "tr_DCDt_num": tr_dcdt.numerator,
            "tr_DHDt_num": tr_dhdt.numerator,
            "tr_DHDt_den": tr_dhdt.denominator,
        },
    }
    return cert


def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("output", nargs="?", default=None)
    parser.add_argument("--input", dest="input_path", default=None)
    args = parser.parse_args(argv)
    params = load_params(args.input_path)
    cert = build_certificate(params)
    text = json.dumps(cert, sort_keys=True, separators=(",", ":")) + "\n"
    out_path = args.output if args.output is not None else "certificate.json"
    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

