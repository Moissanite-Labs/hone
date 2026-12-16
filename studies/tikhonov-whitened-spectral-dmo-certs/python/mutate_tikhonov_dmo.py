#!/usr/bin/env python3
"""Mutation-kill harness for the Tikhonov-whitened spectral and DMO certificate suite.

Pure standard library, zero bare assertion statements.
Tests 68 distinct real mutants across three orthogonal layers:
  1. 28 Python verifier source mutants (killed via non-zero exit or cert divergence),
  2. 20 C11 verifier/benchmark source mutants (compiled and run in a temp dir),
  3. 20 adversarial JSON input overrides passed to the unmodified Python verifier.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile


STUDY_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY_SRC = os.path.join(STUDY_DIR, "python", "verify_tikhonov_dmo.py")
C_SRC = os.path.join(STUDY_DIR, "src", "tikhonov_dmo_cert.c")
GOLDEN_CERT = os.path.join(STUDY_DIR, "certificate.json")


def apply_unique_patch(source, old, new, name):
    count = source.count(old)
    if count != 1:
        raise ValueError("mutant %s target count=%d (expected 1)" % (name, count))
    return source.replace(old, new, 1)


def py_mutants():
    return [
        ("py_01_beta_half_to_third", '"beta": [1, 2],', '"beta": [1, 3],'),
        ("py_02_lamH_too_small", '"lamH": 8,', '"lamH": 3,'),
        ("py_03_mu_too_small", '"mu": 20,', '"mu": 1,'),
        ("py_04_a_reg_zero", '"a_reg": 1,', '"a_reg": 0,'),
        ("py_05_tikhonov_plus_to_minus",
         "c_mat = mat_add(mat_scale(1 - beta, h_mat), mat_scale(beta, mat_ident(n4, Fraction(1, 1))))",
         "c_mat = mat_sub(mat_scale(1 - beta, h_mat), mat_scale(beta, mat_ident(n4, Fraction(1, 1))))"),
        ("py_06_sharp_factor_drop_beta",
         "sharp_factor = (1 - beta) * lam_h + beta",
         "sharp_factor = (1 - beta) * lam_h"),
        ("py_07_loose_factor_drop_beta",
         "loose_factor = lam_h + beta",
         "loose_factor = lam_h - beta"),
        ("py_08_frob_cap_mul_beta",
         "frob_cap = tr_dcdt / beta",
         "frob_cap = tr_dcdt * beta"),
        ("py_09_bareiss_sign_flip",
         "return sign * a[n - 1][n - 1]",
         "return -sign * a[n - 1][n - 1]"),
        ("py_10_bareiss_cross_plus",
         "num = a[k][k] * a[i][j] - a[i][k] * a[k][j]",
         "num = a[k][k] * a[i][j] + a[i][k] * a[k][j]"),
        ("py_11_trace_mul_order",
         "return trace_mat(mat_mul(mat_mul(delta, c), transpose(delta)))",
         "return trace_mat(mat_mul(delta, c))"),
        ("py_12_bernoulli_rhs_exponent",
         "bern_rhs = (ba ** (bk - 1)) * (ba + bk * bb)",
         "bern_rhs = (ba ** bk) * (ba + bk * bb)"),
        ("py_13_rank1_gamma_change",
         '"rank1_gamma": 7,',
         '"rank1_gamma": 5,'),
        ("py_14_rank1_nonzero_h22",
         "r_h = [[frac(rank1_h), Fraction(0, 1)], [Fraction(0, 1), Fraction(0, 1)]]",
         "r_h = [[frac(rank1_h), Fraction(0, 1)], [Fraction(0, 1), Fraction(1, 1)]]"),
        ("py_15_large_lamH_sub_inv_beta",
         '"large_lamH": 100,',
         '"large_lamH": 1,'),
        ("py_16_large_c11_drop_beta",
         "large_c11 = (1 - beta) * large_lam + beta",
         "large_c11 = (1 - beta) * large_lam"),
        ("py_17_large_lambda_minus_mul",
         "large_lambda_minus = large_delta_sq / large_c11",
         "large_lambda_minus = large_delta_sq * large_c11"),
        ("py_18_dual_joint_drop_h2",
         "h_joint2 = mat_add(mat_add(h1_mat, h2_mat), mat_scale(2 * a_reg, mat_ident(n4, Fraction(1, 1))))",
         "h_joint2 = mat_add(h1_mat, mat_scale(2 * a_reg, mat_ident(n4, Fraction(1, 1))))"),
        ("py_19_dual_joint_wrong_reg",
         "h_joint2 = mat_add(mat_add(h1_mat, h2_mat), mat_scale(2 * a_reg, mat_ident(n4, Fraction(1, 1))))",
         "h_joint2 = mat_add(mat_add(h1_mat, h2_mat), mat_scale(a_reg, mat_ident(n4, Fraction(1, 1))))"),
        ("py_20_orth_joint2_drop_gamma_sq",
         "orth_joint2 = orth_loop1 + orth_loop2 + 2 * int(a_reg) * orth_gamma * orth_gamma",
         "orth_joint2 = orth_loop1 + orth_loop2 + 2 * int(a_reg)"),
        ("py_21_reg_h2_too_small",
         "reg_h2 = reg_k * int(a_reg) + 1",
         "reg_h2 = reg_k * int(a_reg)"),
        ("py_22_minimax_min_instead_of_max",
         "theta_worst.append(max(k_theta, 8 - k_theta))",
         "theta_worst.append(min(k_theta, 8 - k_theta))"),
        ("py_23_dmo_k_invert",
         "k_value = (weighted_sum ** total_w) / ((total_w ** total_w) * weighted_prod)",
         "k_value = ((total_w ** total_w) * weighted_prod) / (weighted_sum ** total_w)"),
        ("py_24_dmo_kl_wrong_denom",
         "kl_value = kl_value * ((weighted_sum / (total_w * p)) ** w)",
         "kl_value = kl_value * ((weighted_sum / p) ** w)"),
        ("py_25_dmo_sharp_equal_probs",
         '{"name": "d2_sharp", "w": [1, 1], "p": [[9, 10], [1, 10]]},',
         '{"name": "d2_sharp", "w": [1, 1], "p": [[1, 2], [1, 2]]},'),
        ("py_26_dmo_d3_weights",
         '{"name": "d3", "w": [1, 2, 3], "p": [[1, 2], [1, 3], [1, 6]]},',
         '{"name": "d3", "w": [1, 1, 1], "p": [[1, 2], [1, 3], [1, 6]]},'),
        ("py_27_sweep_reverse",
         '"sweep_M": [1, 2, 4, 8, 16],',
         '"sweep_M": [16, 8, 4, 2, 1],'),
        ("py_28_two_depth_gap_sign",
         "gap_rhs = 4 * p1_int * p2_int + (p1_int - p2_int) ** 2",
         "gap_rhs = 4 * p1_int * p2_int - (p1_int - p2_int) ** 2"),
    ]


def c_mutants():
    return [
        ("c_01_mu_too_small",
         "const int64_t mu = 20;",
         "const int64_t mu = 1;"),
        ("c_02_lamH_too_small",
         "const int64_t lam_h = 8;",
         "const int64_t lam_h = 3;"),
        ("c_03_a_reg_zero",
         "const int64_t a_reg = 1;",
         "const int64_t a_reg = 0;"),
        ("c_04_bareiss_negate",
         "*out = sign * a[n - 1][n - 1];",
         "*out = -sign * a[n - 1][n - 1];"),
        ("c_05_bareiss_plus",
         "int64_t num = a[k][k] * a[i][j] - a[i][k] * a[k][j];",
         "int64_t num = a[k][k] * a[i][j] + a[i][k] * a[k][j];"),
        ("c_06_sharp_factor_wrong",
         "sharp_factor = rat_add(rat_mul(rat_make(1, 2), rat_make(lam_h, 1)), beta);",
         "sharp_factor = rat_mul(rat_make(1, 2), rat_make(lam_h, 1));"),
        ("c_07_loose_factor_wrong",
         "loose_factor = rat_add(rat_make(lam_h, 1), beta);",
         "loose_factor = rat_make(lam_h, 1);"),
        ("c_08_bernoulli_rhs_wrong",
         "bern_rhs = ipow64(ba, bk - 1) * (ba + bk * bb);",
         "bern_rhs = ipow64(ba, bk) * (ba + bk * bb);"),
        ("c_09_rank1_gamma_change",
         "const int64_t rank1_gamma = 7;",
         "const int64_t rank1_gamma = 6;"),
        ("c_10_rank1_h22_nonzero",
         "int64_t r_h[4] = {rank1_h, 0, 0, 0};",
         "int64_t r_h[4] = {rank1_h, 0, 0, 1};"),
        ("c_11_large_lam_small",
         "const int64_t large_lam = 100;",
         "const int64_t large_lam = 1;"),
        ("c_12_large_lambda_minus_mul",
         "large_lambda_minus = rat_div(rat_make(large_delta_sq, 1), large_c11);",
         "large_lambda_minus = rat_mul(rat_make(large_delta_sq, 1), large_c11);"),
        ("c_13_dual1_wrong_sign",
         "dual1[i] = h2_mat[i] + (diag ? a_reg : 0);",
         "dual1[i] = h2_mat[i] - (diag ? a_reg : 0);"),
        ("c_14_orth_joint2_drop_gamma_sq",
         "int64_t orth_joint2 = orth_loop1 + orth_loop2 + 2 * a_reg * orth_gamma * orth_gamma;",
         "int64_t orth_joint2 = orth_loop1 + orth_loop2 + 2 * a_reg;"),
        ("c_15_reg_h2_too_small",
         "int64_t reg_h2 = reg_k * a_reg + 1;",
         "int64_t reg_h2 = reg_k * a_reg;"),
        ("c_16_minimax_min",
         "theta_worst[kt - 1] = kt > other ? kt : other;",
         "theta_worst[kt - 1] = kt < other ? kt : other;"),
        ("c_17_dmo_sharp_prob",
         "p_sharp[0] = rat_make(9, 10);",
         "p_sharp[0] = rat_make(1, 10);"),
        ("c_18_dmo_d3_weight",
         "int64_t w3[3] = {1, 2, 3};",
         "int64_t w3[3] = {1, 1, 1};"),
        ("c_19_sweep_nonmono",
         "int64_t sweep_m[5] = {1, 2, 4, 8, 16};",
         "int64_t sweep_m[5] = {1, 4, 2, 8, 16};"),
        ("c_20_two_depth_gap_sign",
         "int64_t gap_rhs = 4 * p1i * p2i + (p1i - p2i) * (p1i - p2i);",
         "int64_t gap_rhs = 4 * p1i * p2i - (p1i - p2i) * (p1i - p2i);"),
    ]


def input_mutants():
    return [
        ("in_01_beta_zero", {"beta": [0, 1]}),
        ("in_02_beta_one", {"beta": [1, 1]}),
        ("in_03_beta_neg", {"beta": [-1, 2]}),
        ("in_04_beta_bad_den", {"beta": [1, 0]}),
        ("in_05_lamH_neg", {"lamH": -1}),
        ("in_06_lamH_below_eigs", {"lamH": 2}),
        ("in_07_mu_zero", {"mu": 0}),
        ("in_08_mu_below_rayleigh", {"mu": 1}),
        ("in_09_a_reg_zero", {"a_reg": 0}),
        ("in_10_H_indefinite", {"H": [[-4, 1, 0, 1], [1, 3, 1, 0], [0, 1, 5, 1], [1, 0, 1, 4]]}),
        ("in_11_H1_indefinite", {"H1": [[-5, 1, 0, 0], [1, 4, 1, 0], [0, 1, 6, 0], [0, 0, 0, 3]]}),
        ("in_12_H2_indefinite", {"H2": [[-3, 0, 1, 0], [0, 6, 0, 1], [1, 0, 4, 1], [0, 1, 1, 5]]}),
        ("in_13_rank1_gamma_zero", {"rank1_gamma": 0}),
        ("in_14_large_lamH_small", {"large_lamH": 1}),
        ("in_15_orth_h2_zero", {"orth_h2": 0}),
        ("in_16_orth_gamma_zero", {"orth_gamma": 0}),
        ("in_17_dmo_weight_zero", {"dmo_configs": [
            {"name": "d2_uniform", "w": [0, 1], "p": [[1, 2], [1, 2]]},
            {"name": "d2_sharp", "w": [1, 1], "p": [[9, 10], [1, 10]]},
            {"name": "d3", "w": [1, 2, 3], "p": [[1, 2], [1, 3], [1, 6]]},
            {"name": "d4_const", "w": [1, 1, 1, 1], "p": [[3, 8], [3, 8], [3, 8], [3, 8]]},
        ]}),
        ("in_18_dmo_prob_zero", {"dmo_configs": [
            {"name": "d2_uniform", "w": [1, 1], "p": [[0, 1], [1, 2]]},
            {"name": "d2_sharp", "w": [1, 1], "p": [[9, 10], [1, 10]]},
            {"name": "d3", "w": [1, 2, 3], "p": [[1, 2], [1, 3], [1, 6]]},
            {"name": "d4_const", "w": [1, 1, 1, 1], "p": [[3, 8], [3, 8], [3, 8], [3, 8]]},
        ]}),
        ("in_19_sweep_nonmono", {"sweep_M": [1, 4, 2, 8, 16]}),
        ("in_20_sweep_bad_start", {"sweep_M": [2, 4, 8, 16, 32]}),
    ]


def run_all():
    with open(PY_SRC, "r", encoding="utf-8") as fh:
        py_orig = fh.read()
    with open(C_SRC, "r", encoding="utf-8") as fh:
        c_orig = fh.read()
    with open(GOLDEN_CERT, "rb") as fh:
        golden_bytes = fh.read()

    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""

    killed = 0
    survived = []
    tmpdir = tempfile.mkdtemp(prefix="tikhonov_dmo_mut_")
    try:
        # 1. Python source mutants
        for name, old, new in py_mutants():
            mut_src = apply_unique_patch(py_orig, old, new, name)
            mut_py = os.path.join(tmpdir, name + ".py")
            out_json = os.path.join(tmpdir, name + ".json")
            with open(mut_py, "w", encoding="utf-8") as fh:
                fh.write(mut_src)
            res = subprocess.run(
                [sys.executable, "-I", "-B", mut_py, out_json],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
            )
            if res.returncode != 0:
                killed += 1
            else:
                with open(out_json, "rb") as fh:
                    out_bytes = fh.read()
                if out_bytes != golden_bytes:
                    killed += 1
                else:
                    survived.append(name)

        # 2. C11 source mutants
        for name, old, new in c_mutants():
            mut_src = apply_unique_patch(c_orig, old, new, name)
            mut_c = os.path.join(tmpdir, name + ".c")
            mut_bin = os.path.join(tmpdir, name + ".bin")
            out_json = os.path.join(tmpdir, name + ".json")
            with open(mut_c, "w", encoding="utf-8") as fh:
                fh.write(mut_src)
            comp = subprocess.run(
                ["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-pedantic", "-O2",
                 "-o", mut_bin, mut_c, "-lm"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
            )
            if comp.returncode != 0:
                raise RuntimeError("C11 mutant %s failed to compile: %s" % (name, comp.stderr.decode("utf-8", "replace")))
            res = subprocess.run(
                [mut_bin, out_json],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
            )
            if res.returncode != 0:
                killed += 1
            else:
                with open(out_json, "rb") as fh:
                    out_bytes = fh.read()
                if out_bytes != golden_bytes:
                    killed += 1
                else:
                    survived.append(name)

        # 3. Adversarial JSON input override mutants
        for name, override in input_mutants():
            in_json = os.path.join(tmpdir, name + "_in.json")
            out_json = os.path.join(tmpdir, name + "_out.json")
            with open(in_json, "w", encoding="utf-8") as fh:
                json.dump(override, fh)
            res = subprocess.run(
                [sys.executable, "-I", "-B", PY_SRC, "--input", in_json, out_json],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
            )
            if res.returncode != 0:
                killed += 1
            else:
                survived.append(name)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    total = len(py_mutants()) + len(c_mutants()) + len(input_mutants())
    print("MUTATION_SUMMARY killed=%d total=%d survived=%d" % (killed, total, len(survived)))
    if survived:
        sys.stderr.write("SURVIVED MUTANTS: %r\n" % (survived,))
        return 1
    if total < 60 or killed != total:
        sys.stderr.write("mutation gate failed: %d/%d\n" % (killed, total))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(run_all())
