/* Exact Tikhonov-whitened spectral and DMO certificate verifier (ISO C11).
   Mode 1 recomputes every exact integer and rational check and writes the
   canonical compact JSON certificate byte-identical to the Python verifier.
   Mode 2 (--bench) runs double-precision kernels with Cholesky certification.
   Prior art: arXiv:2610.11226 and arXiv:2612.14712. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>

typedef struct {
    int64_t n;
    int64_t d;
} Rat;

static uint64_t iabs64(int64_t x) {
    return x < 0 ? (uint64_t)(-(x + 1)) + 1u : (uint64_t)x;
}

static uint64_t ugcd(uint64_t a, uint64_t b) {
    while (b != 0) {
        uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

static Rat rat_make(int64_t n, int64_t d) {
    Rat r;
    uint64_t g;
    if (d == 0) {
        fprintf(stderr, "error: zero denominator\n");
        exit(1);
    }
    if (d < 0) {
        n = -n;
        d = -d;
    }
    if (n == 0) {
        r.n = 0;
        r.d = 1;
        return r;
    }
    g = ugcd(iabs64(n), (uint64_t)d);
    r.n = n / (int64_t)g;
    r.d = d / (int64_t)g;
    return r;
}

static Rat rat_mul(Rat a, Rat b) {
    uint64_t g1 = ugcd(iabs64(a.n), (uint64_t)b.d);
    uint64_t g2 = ugcd(iabs64(b.n), (uint64_t)a.d);
    int64_t an = a.n / (int64_t)g1;
    int64_t bd = b.d / (int64_t)g1;
    int64_t bn = b.n / (int64_t)g2;
    int64_t ad = a.d / (int64_t)g2;
    return rat_make(an * bn, ad * bd);
}

static Rat rat_add(Rat a, Rat b) {
    return rat_make(a.n * b.d + b.n * a.d, a.d * b.d);
}

static Rat rat_div(Rat a, Rat b) {
    Rat inv;
    if (b.n == 0) {
        fprintf(stderr, "error: division by zero rational\n");
        exit(1);
    }
    inv = rat_make(b.d, b.n);
    return rat_mul(a, inv);
}

static Rat rat_pow(Rat a, int64_t e) {
    Rat r;
    int64_t i;
    r = rat_make(1, 1);
    for (i = 0; i < e; i++) {
        r = rat_mul(r, a);
    }
    return r;
}

static int rat_eq(Rat a, Rat b) {
    return a.n == b.n && a.d == b.d;
}

static int rat_le(Rat a, Rat b) {
    return a.n * b.d <= b.n * a.d;
}

static int rat_lt(Rat a, Rat b) {
    return a.n * b.d < b.n * a.d;
}

static int64_t ipow64(int64_t base, int64_t e) {
    int64_t r = 1;
    int64_t i;
    for (i = 0; i < e; i++) {
        r = r * base;
    }
    return r;
}

static void bareiss_det(const int64_t *m, int n, int64_t *out) {
    int64_t a[4][4];
    int64_t prev = 1;
    int64_t sign = 1;
    int i;
    int j;
    int k;
    if (n == 0) {
        *out = 1;
        return;
    }
    for (i = 0; i < n; i++) {
        for (j = 0; j < n; j++) {
            a[i][j] = m[i * 4 + j];
        }
    }
    for (k = 0; k < n - 1; k++) {
        if (a[k][k] == 0) {
            int swap = -1;
            for (i = k + 1; i < n; i++) {
                if (a[i][k] != 0) {
                    swap = i;
                    break;
                }
            }
            if (swap < 0) {
                *out = 0;
                return;
            }
            for (j = 0; j < n; j++) {
                int64_t tmp = a[k][j];
                a[k][j] = a[swap][j];
                a[swap][j] = tmp;
            }
            sign = -sign;
        }
        for (i = k + 1; i < n; i++) {
            for (j = k + 1; j < n; j++) {
                int64_t num = a[k][k] * a[i][j] - a[i][k] * a[k][j];
                if (num % prev != 0) {
                    fprintf(stderr, "error: Bareiss division is not exact\n");
                    exit(1);
                }
                a[i][j] = num / prev;
            }
            a[i][k] = 0;
        }
        prev = a[k][k];
        if (prev == 0) {
            *out = 0;
            return;
        }
    }
    *out = sign * a[n - 1][n - 1];
}

static void leading_minors(const int64_t *full, int n, int64_t *out) {
    int k;
    int i;
    int j;
    for (k = 1; k <= n; k++) {
        int64_t sub[16];
        int64_t det = 0;
        for (i = 0; i < 16; i++) {
            sub[i] = 0;
        }
        for (i = 0; i < k; i++) {
            for (j = 0; j < k; j++) {
                sub[i * 4 + j] = full[i * 4 + j];
            }
        }
        bareiss_det(sub, k, &det);
        out[k - 1] = det;
    }
}

static int all_positive(const int64_t *v, int n) {
    int i;
    for (i = 0; i < n; i++) {
        if (v[i] <= 0) {
            return 0;
        }
    }
    return 1;
}

static void mat4_mul(const int64_t *a, const int64_t *b, int64_t *out) {
    int i;
    int j;
    int k;
    for (i = 0; i < 4; i++) {
        for (j = 0; j < 4; j++) {
            int64_t s = 0;
            for (k = 0; k < 4; k++) {
                s += a[i * 4 + k] * b[k * 4 + j];
            }
            out[i * 4 + j] = s;
        }
    }
}

static void mat4_transpose(const int64_t *a, int64_t *out) {
    int i;
    int j;
    for (i = 0; i < 4; i++) {
        for (j = 0; j < 4; j++) {
            out[j * 4 + i] = a[i * 4 + j];
        }
    }
}

static int64_t trace4(const int64_t *m) {
    return m[0] + m[5] + m[10] + m[15];
}

static int64_t trace_delta_m_delta_t4(const int64_t *delta, const int64_t *m) {
    int64_t dt[16];
    int64_t tmp[16];
    int64_t m2[16];
    mat4_transpose(delta, dt);
    mat4_mul(delta, m, tmp);
    mat4_mul(tmp, dt, m2);
    return trace4(m2);
}

static int64_t trace2_delta_m_delta_t(const int64_t *delta, const int64_t *m) {
    int64_t tmp[4];
    int64_t m2[4];
    int i;
    int j;
    int k;
    for (i = 0; i < 2; i++) {
        for (j = 0; j < 2; j++) {
            int64_t s = 0;
            for (k = 0; k < 2; k++) {
                s += delta[i * 2 + k] * m[k * 2 + j];
            }
            tmp[i * 2 + j] = s;
        }
    }
    for (i = 0; i < 2; i++) {
        for (j = 0; j < 2; j++) {
            int64_t s = 0;
            for (k = 0; k < 2; k++) {
                s += tmp[i * 2 + k] * delta[j * 2 + k];
            }
            m2[i * 2 + j] = s;
        }
    }
    return m2[0] + m2[3];
}

static int g_checks = 0;

static int chk(int cond, const char *name) {
    g_checks++;
    if (!cond) {
        fprintf(stderr, "check failed: %s\n", name);
        return 0;
    }
    return 1;
}

typedef struct {
    Rat s_val;
    Rat p_val;
    Rat k_val;
    Rat kl_val;
    int64_t w_total;
} DmoVals;

static DmoVals dmo_eval(const int64_t *ws, const Rat *ps, int n) {
    DmoVals v;
    Rat s_val = rat_make(0, 1);
    Rat p_val = rat_make(1, 1);
    Rat kl = rat_make(1, 1);
    int64_t w_total = 0;
    int i;
    for (i = 0; i < n; i++) {
        if (ws[i] <= 0 || ps[i].n <= 0) {
            fprintf(stderr, "error: DMO weights and likelihoods must be positive\n");
            exit(1);
        }
        w_total += ws[i];
        s_val = rat_add(s_val, rat_mul(rat_make(ws[i], 1), ps[i]));
        p_val = rat_mul(p_val, rat_pow(ps[i], ws[i]));
    }
    for (i = 0; i < n; i++) {
        Rat ratio = rat_div(s_val, rat_mul(rat_make(w_total, 1), ps[i]));
        kl = rat_mul(kl, rat_pow(ratio, ws[i]));
    }
    v.s_val = s_val;
    v.p_val = p_val;
    v.w_total = w_total;
    v.k_val = rat_div(rat_pow(s_val, w_total),
                      rat_mul(rat_make(ipow64(w_total, w_total), 1), p_val));
    v.kl_val = kl;
    return v;
}

static int dmo_check_config(const char *name, const int64_t *ws, const Rat *ps, int n, DmoVals *out) {
    DmoVals v = dmo_eval(ws, ps, n);
    Rat amgm_lhs = rat_mul(rat_make(ipow64(v.w_total, v.w_total), 1), v.p_val);
    Rat amgm_rhs = rat_pow(v.s_val, v.w_total);
    Rat r_sum = rat_make(0, 1);
    Rat p_mix = rat_div(v.s_val, rat_make(v.w_total, 1));
    Rat pis[8];
    Rat rs[8];
    int ratio_ok = 1;
    int cross_ok = 1;
    int all_equal = 1;
    int i;
    int j;
    int ok = 1;
    for (i = 1; i < n; i++) {
        if (!rat_eq(ps[i], ps[0])) {
            all_equal = 0;
        }
    }
    for (i = 0; i < n; i++) {
        pis[i] = rat_make(ws[i], v.w_total);
        rs[i] = rat_div(rat_mul(rat_make(ws[i], 1), ps[i]), v.s_val);
        r_sum = rat_add(r_sum, rs[i]);
        if (!rat_eq(rat_div(pis[i], rs[i]), rat_div(p_mix, ps[i]))) {
            ratio_ok = 0;
        }
    }
    for (i = 0; i < n; i++) {
        for (j = 0; j < n; j++) {
            Rat lhs_cr = rat_div(rat_div(rs[i], pis[i]), rat_div(rs[j], pis[j]));
            Rat rhs_cr = rat_div(ps[i], ps[j]);
            if (!rat_eq(lhs_cr, rhs_cr)) {
                cross_ok = 0;
            }
        }
    }
    ok = chk(rat_le(amgm_lhs, amgm_rhs), name) && ok;
    ok = chk((rat_eq(amgm_lhs, amgm_rhs) == all_equal), name) && ok;
    ok = chk(rat_eq(v.kl_val, v.k_val), name) && ok;
    ok = chk(rat_eq(r_sum, rat_make(1, 1)), name) && ok;
    ok = chk(ratio_ok && cross_ok, name) && ok;
    ok = chk(!rat_lt(v.k_val, rat_make(1, 1)), name) && ok;
    *out = v;
    return ok;
}

static void emit_list(FILE *f, const int64_t *v, int n) {
    int i;
    fputc('[', f);
    for (i = 0; i < n; i++) {
        if (i > 0) {
            fputc(',', f);
        }
        fprintf(f, "%lld", (long long)v[i]);
    }
    fputc(']', f);
}

static int run_certificate(const char *out_path) {
    static const int64_t h_mat[16] = {4, 1, 0, 1, 1, 3, 1, 0, 0, 1, 5, 1, 1, 0, 1, 4};
    static const int64_t delta_mat[16] = {1, 0, 2, 0, 0, 1, 0, 1, 1, 1, 0, 0, 0, 0, 1, 2};
    static const int64_t h1_mat[16] = {5, 1, 0, 0, 1, 4, 1, 0, 0, 1, 6, 0, 0, 0, 0, 3};
    static const int64_t h2_mat[16] = {3, 0, 1, 0, 0, 6, 0, 1, 1, 0, 4, 1, 0, 1, 1, 5};
    const int64_t lam_h = 8;
    const int64_t mu = 20;
    const int64_t a_reg = 1;
    Rat beta = rat_make(1, 2);
    int64_t c2[16];
    int64_t sharp2[16];
    int64_t loose2[16];
    int64_t mu_mat[16];
    int64_t frob_mat[16];
    int64_t dt[16];
    int64_t dtd[16];
    int64_t c_minors[4];
    int64_t cmb_minors[4];
    int64_t sharp_minors[4];
    int64_t loose_minors[4];
    int64_t mu_minors[4];
    int64_t frob_minors[4];
    int64_t dual_minors1[4];
    int64_t dual_minors2[4];
    int64_t tr_dhdt = 0;
    int64_t t2_val = 0;
    Rat tr_dcdt;
    Rat sharp_factor;
    Rat loose_factor;
    int i;
    int ok = 1;

    for (i = 0; i < 16; i++) {
        int diag = (i % 5 == 0);
        c2[i] = h_mat[i] + (diag ? 1 : 0);
        sharp2[i] = (diag ? lam_h : 0) - h_mat[i];
        loose2[i] = (diag ? 2 * lam_h : 0) - h_mat[i];
    }
    mat4_transpose(delta_mat, dt);
    mat4_mul(dt, delta_mat, dtd);
    for (i = 0; i < 16; i++) {
        mu_mat[i] = (mu / 2) * c2[i] - dtd[i];
    }
    tr_dhdt = trace_delta_m_delta_t4(delta_mat, h_mat);
    t2_val = trace_delta_m_delta_t4(delta_mat, c2);
    tr_dcdt = rat_make(t2_val, 2);
    for (i = 0; i < 16; i++) {
        int diag = (i % 5 == 0);
        frob_mat[i] = (diag ? t2_val : 0) - dtd[i];
    }
    sharp_factor = rat_add(rat_mul(rat_make(1, 2), rat_make(lam_h, 1)), beta);
    loose_factor = rat_add(rat_make(lam_h, 1), beta);
    leading_minors(c2, 4, c_minors);
    leading_minors(h_mat, 4, cmb_minors);
    leading_minors(sharp2, 4, sharp_minors);
    leading_minors(loose2, 4, loose_minors);
    leading_minors(mu_mat, 4, mu_minors);
    leading_minors(frob_mat, 4, frob_minors);
    ok = chk(all_positive(c_minors, 4), "C_positive_definite") && ok;
    ok = chk(all_positive(cmb_minors, 4), "C_minus_betaI_positive_definite") && ok;
    ok = chk(all_positive(sharp_minors, 4), "sharp_upper_positive_definite") && ok;
    ok = chk(all_positive(loose_minors, 4), "loose_upper_positive_definite") && ok;
    ok = chk(all_positive(mu_minors, 4), "muC_minus_DtD_positive_definite") && ok;
    ok = chk(all_positive(frob_minors, 4), "frobenius_cap_positive_definite") && ok;
    ok = chk(rat_le(sharp_factor, loose_factor), "sharp_factor_le_loose_factor") && ok;
    {
        Rat frob_sq = rat_make(0, 1);
        int64_t tr_check = tr_dhdt;
        for (i = 0; i < 16; i++) {
            frob_sq = rat_add(frob_sq, rat_make(delta_mat[i] * delta_mat[i], 1));
        }
        {
            Rat expect = rat_add(rat_mul(rat_make(1, 2), rat_make(tr_check, 1)),
                                  rat_mul(beta, frob_sq));
            ok = chk(rat_eq(tr_dcdt, expect), "trace_decomposition") && ok;
        }
        ok = chk(!rat_lt(tr_dcdt, rat_mul(beta, frob_sq)) && tr_dhdt >= 0, "trace_ge_beta_frobenius") && ok;
    }
    int64_t bern_lhs = 0;
    int64_t bern_rhs = 0;
    {
        int64_t ba = 3;
        int64_t bb = 2;
        int64_t bk = 4;
        bern_lhs = ipow64(ba + bb, bk);
        bern_rhs = ipow64(ba, bk - 1) * (ba + bk * bb);
        ok = chk(bern_lhs >= bern_rhs && (bern_lhs - bern_rhs) > 0, "bernoulli_witness") && ok;
    }
    /* rank-1 OOD witness */
    const int64_t rank1_h = 4;
    const int64_t rank1_gamma = 7;
    const int64_t rank1_b = 1000;
    int64_t r_tr_h = 0;
    Rat r_tr_c;
    {
        int64_t r_h[4] = {rank1_h, 0, 0, 0};
        int64_t r_delta[4] = {0, rank1_gamma, 0, 0};
        int64_t r_c2[4] = {(rank1_h + 1), 0, 0, 1};
        int64_t r_t2 = trace2_delta_m_delta_t(r_delta, r_c2);
        Rat r_e2_sq = rat_make(rank1_gamma * rank1_gamma, 1);
        r_tr_h = trace2_delta_m_delta_t(r_delta, r_h);
        r_tr_c = rat_make(r_t2, 2);
        ok = chk(r_tr_h == 0, "rank1_trace_H_zero") && ok;
        ok = chk((rank1_b + 1) * (rank1_b + 1) > rank1_b, "rank1_unbounded_witness") && ok;
        ok = chk(rat_eq(r_tr_c, rat_mul(beta, r_e2_sq)), "rank1_tikhonov_cap_equality") && ok;
        ok = chk(r_h[3] == 0 && rank1_gamma * rank1_gamma > 0, "rank1_kernel_qH_zero") && ok;
    }
    /* large-spectrum witness */
    Rat large_c11;
    Rat large_lambda_minus;
    Rat large_lambda_plus;
    {
        const int64_t large_lam = 100;
        const int64_t large_delta_sq = 100;
        large_c11 = rat_add(rat_mul(rat_make(1, 2), rat_make(large_lam, 1)), beta);
        large_lambda_minus = rat_div(rat_make(large_delta_sq, 1), large_c11);
        large_lambda_plus = rat_mul(large_c11, rat_make(large_delta_sq, 1));
        ok = chk(rat_lt(rat_div(large_lambda_minus, beta), rat_make(large_delta_sq, 1)),
                 "large_spectrum_Mminus_does_not_cap") && ok;
        ok = chk(rat_eq(rat_mul(large_c11, large_lambda_minus), rat_make(large_delta_sq, 1)),
                 "large_spectrum_sharp_caps") && ok;
        ok = chk(!rat_lt(rat_div(large_lambda_plus, beta), rat_make(large_delta_sq, 1)),
                 "large_spectrum_Mplus_caps") && ok;
        ok = chk(rat_lt(rat_div(rat_make(1, 1), beta), rat_make(large_lam, 1)),
                 "large_spectrum_lamH_gt_inv_beta") && ok;
    }
    /* dual loop */
    int64_t orth_h2 = 7;
    int64_t orth_gamma = 5;
    int64_t orth_loop1 = 0;
    int64_t orth_loop2 = orth_h2 * orth_gamma * orth_gamma;
    int64_t orth_joint2 = orth_loop1 + orth_loop2 + 2 * a_reg * orth_gamma * orth_gamma;
    int64_t reg_k = 1000;
    int64_t reg_h2 = reg_k * a_reg + 1;
    int64_t reg_joint2 = reg_h2 + 2 * a_reg;
    int64_t theta_worst[7];
    {
        int64_t dual1[16];
        int64_t dual2[16];
        for (i = 0; i < 16; i++) {
            int diag = (i % 5 == 0);
            dual1[i] = h2_mat[i] + (diag ? a_reg : 0);
            dual2[i] = h1_mat[i] + (diag ? a_reg : 0);
        }
        leading_minors(dual1, 4, dual_minors1);
        leading_minors(dual2, 4, dual_minors2);
        ok = chk(all_positive(dual_minors1, 4), "dual_joint_dominates_pass1") && ok;
        ok = chk(all_positive(dual_minors2, 4), "dual_joint_dominates_pass2") && ok;
        {
            int id1 = 1;
            int id2 = 1;
            for (i = 0; i < 16; i++) {
                int diag = (i % 5 == 0);
                int64_t joint2 = h1_mat[i] + h2_mat[i] + (diag ? 2 * a_reg : 0);
                int64_t expect1 = h1_mat[i] + (diag ? a_reg : 0);
                if (joint2 - expect1 != dual1[i]) {
                    id1 = 0;
                }
                if (joint2 - (h2_mat[i] + (diag ? a_reg : 0)) != dual2[i]) {
                    id2 = 0;
                }
            }
            ok = chk(id1, "dual_joint_equals_H2_plus_aI") && ok;
            ok = chk(id2, "dual_joint_equals_H1_plus_aI") && ok;
        }
    }
    ok = chk(orth_loop1 == 0, "orth_loop1_loss_zero") && ok;
    ok = chk(orth_loop2 == orth_h2 * orth_gamma * orth_gamma && orth_loop2 > 0, "orth_loop2_positive") && ok;
    ok = chk(orth_loop2 <= orth_joint2, "orth_loop2_le_joint2") && ok;
    ok = chk(reg_h2 > reg_k * a_reg, "reg_loop2_exceeds_K_loop1") && ok;
    ok = chk(reg_h2 <= reg_joint2, "reg_loop2_le_joint2") && ok;
    {
        int64_t kt;
        int count4 = 0;
        int all_ge4 = 1;
        for (kt = 1; kt <= 7; kt++) {
            int64_t other = 8 - kt;
            theta_worst[kt - 1] = kt > other ? kt : other;
            if (theta_worst[kt - 1] == 4) {
                count4++;
            }
            if (theta_worst[kt - 1] < 4) {
                all_ge4 = 0;
            }
        }
        ok = chk(theta_worst[0] == 7 && theta_worst[3] == 4 && theta_worst[6] == 7 && count4 == 1,
                 "minimax_unique_at_half") && ok;
        ok = chk(all_ge4 && theta_worst[3] == 4, "minimax_half_is_best") && ok;
    }
    /* DMO configs */
    DmoVals d2u;
    DmoVals d2s;
    DmoVals d3v;
    DmoVals d4v;
    {
        int64_t w2[2] = {1, 1};
        Rat p_uniform[2];
        Rat p_sharp[2];
        p_uniform[0] = rat_make(1, 2);
        p_uniform[1] = rat_make(1, 2);
        p_sharp[0] = rat_make(9, 10);
        p_sharp[1] = rat_make(1, 10);
        ok = dmo_check_config("d2_uniform", w2, p_uniform, 2, &d2u) && ok;
        ok = dmo_check_config("d2_sharp", w2, p_sharp, 2, &d2s) && ok;
    }
    {
        int64_t w3[3] = {1, 2, 3};
        Rat p3[3];
        p3[0] = rat_make(1, 2);
        p3[1] = rat_make(1, 3);
        p3[2] = rat_make(1, 6);
        ok = dmo_check_config("d3", w3, p3, 3, &d3v) && ok;
    }
    {
        int64_t w4[4] = {1, 1, 1, 1};
        Rat p4[4];
        int j;
        for (j = 0; j < 4; j++) {
            p4[j] = rat_make(3, 8);
        }
        ok = dmo_check_config("d4_const", w4, p4, 4, &d4v) && ok;
    }
    int64_t sweep_m[5] = {1, 2, 4, 8, 16};
    Rat sweep_k[5];
    {
        int si;
        int mono = 1;
        for (si = 0; si < 5; si++) {
            int64_t denom = sweep_m[si] + 3;
            int64_t w4[4] = {1, 1, 1, 1};
            Rat ps[4];
            DmoVals sv;
            ps[0] = rat_make(sweep_m[si], denom);
            ps[1] = rat_make(1, denom);
            ps[2] = rat_make(1, denom);
            ps[3] = rat_make(1, denom);
            sv = dmo_eval(w4, ps, 4);
            sweep_k[si] = sv.k_val;
            if (si > 0 && !rat_lt(sweep_k[si - 1], sweep_k[si])) {
                mono = 0;
            }
        }
        ok = chk(mono, "sweep_strictly_increasing") && ok;
        ok = chk(rat_eq(sweep_k[0], rat_make(1, 1)), "sweep_starts_at_one") && ok;
    }
    {
        int64_t p1i = 9;
        int64_t p2i = 1;
        int64_t gap_lhs = (p1i + p2i) * (p1i + p2i);
        int64_t gap_rhs = 4 * p1i * p2i + (p1i - p2i) * (p1i - p2i);
        ok = chk(gap_lhs == gap_rhs && gap_lhs == 100, "two_depth_exact_gap") && ok;
    }
    if (!ok) {
        fprintf(stderr, "error: one or more exact checks failed\n");
        return 1;
    }
    {
        FILE *f = fopen(out_path, "w");
        Rat inv_beta_lm = rat_div(large_lambda_minus, beta);
        Rat inv_beta_lp = rat_div(large_lambda_plus, beta);
        Rat lm_sharp_prod = rat_mul(large_c11, large_lambda_minus);
        if (f == NULL) {
            fprintf(stderr, "error: cannot open output path\n");
            return 1;
        }
        fputs("{\"checks\":{", f);
        fprintf(f, "\"all_pass\":1,\"bernoulli_pass\":1,\"dmo_pass\":1,\"dual_pass\":1,");
        fprintf(f, "\"large_pass\":1,\"num_checks\":%d,\"rank1_pass\":1,\"tikhonov_pass\":1},", g_checks);
        fputs("\"dmo\":{", f);
        fprintf(f, "\"amgm_all_pass\":1,");
        fprintf(f, "\"d2_sharp_K_den\":%lld,\"d2_sharp_K_num\":%lld,", (long long)d2s.k_val.d, (long long)d2s.k_val.n);
        fprintf(f, "\"d2_sharp_P_den\":%lld,\"d2_sharp_P_num\":%lld,", (long long)d2s.p_val.d, (long long)d2s.p_val.n);
        fprintf(f, "\"d2_sharp_S_den\":%lld,\"d2_sharp_S_num\":%lld,\"d2_sharp_W\":%lld,",
                (long long)d2s.s_val.d, (long long)d2s.s_val.n, (long long)d2s.w_total);
        fprintf(f, "\"d2_uniform_K_den\":%lld,\"d2_uniform_K_num\":%lld,", (long long)d2u.k_val.d, (long long)d2u.k_val.n);
        fprintf(f, "\"d3_K_den\":%lld,\"d3_K_num\":%lld,\"d3_P_den\":%lld,\"d3_P_num\":%lld,",
                (long long)d3v.k_val.d, (long long)d3v.k_val.n, (long long)d3v.p_val.d, (long long)d3v.p_val.n);
        fprintf(f, "\"d3_S_den\":%lld,\"d3_S_num\":%lld,\"d3_W\":%lld,", (long long)d3v.s_val.d, (long long)d3v.s_val.n, (long long)d3v.w_total);
        fprintf(f, "\"d4_const_K_den\":%lld,\"d4_const_K_num\":%lld,\"d4_const_S_den\":%lld,\"d4_const_S_num\":%lld,\"d4_const_W\":%lld,",
                (long long)d4v.k_val.d, (long long)d4v.k_val.n, (long long)d4v.s_val.d, (long long)d4v.s_val.n, (long long)d4v.w_total);
        fputs("\"kl_product_all_pass\":1,\"sweep_K_den\":", f);
        {
            int64_t dens[5];
            int64_t nums[5];
            int si;
            for (si = 0; si < 5; si++) {
                dens[si] = sweep_k[si].d;
                nums[si] = sweep_k[si].n;
            }
            emit_list(f, dens, 5);
            fputs(",\"sweep_K_num\":", f);
            emit_list(f, nums, 5);
            fputs(",\"sweep_M\":", f);
            emit_list(f, sweep_m, 5);
        }
        fputs(",\"sweep_strict_mono\":1,\"two_depth_gap_pass\":1},", f);
        fputs("\"dual_loop\":{", f);
        fprintf(f, "\"a\":%lld,\"joint2_minus_H1_aI_minors\":", (long long)a_reg);
        emit_list(f, dual_minors1, 4);
        fputs(",\"joint2_minus_H2_aI_minors\":", f);
        emit_list(f, dual_minors2, 4);
        fprintf(f, ",\"minimax_unique_pass\":1,\"minimax_worst_x8\":");
        emit_list(f, theta_worst, 7);
        fprintf(f, ",\"orth_gamma\":%lld,\"orth_h1\":3,\"orth_h2\":%lld,\"orth_joint2_loss\":%lld,",
                (long long)orth_gamma, (long long)orth_h2, (long long)orth_joint2);
        fprintf(f, "\"orth_loop1_loss\":%lld,\"orth_loop2_loss\":%lld,\"reg_K\":%lld,\"reg_h2\":%lld,",
                (long long)orth_loop1, (long long)orth_loop2, (long long)reg_k, (long long)reg_h2);
        fprintf(f, "\"reg_joint2_loss\":%lld,\"reg_loop1_reg_loss\":%lld,\"reg_loop2_loss\":%lld},",
                (long long)reg_joint2, (long long)a_reg, (long long)reg_h2);
        fputs("\"schema\":\"tikhonov-dmo-cert-v1\",\"tikhonov\":{", f);
        fputs("\"C_minors\":", f);
        emit_list(f, c_minors, 4);
        fputs(",\"C_minus_betaI_minors\":", f);
        emit_list(f, cmb_minors, 4);
        fprintf(f, ",\"bernoulli_gap\":%lld,\"bernoulli_lhs\":%lld,\"bernoulli_rhs\":%lld,",
                (long long)(bern_lhs - bern_rhs), (long long)bern_lhs, (long long)bern_rhs);
        fprintf(f, "\"beta_den\":%lld,\"beta_num\":%lld,\"frob_cap_minors\":", (long long)beta.d, (long long)beta.n);
        emit_list(f, frob_minors, 4);
        fprintf(f, ",\"lamH\":%lld,\"large_c11_den\":%lld,\"large_c11_num\":%lld,\"large_delta_sq\":100,",
                (long long)lam_h, (long long)large_c11.d, (long long)large_c11.n);
        fprintf(f, "\"large_inv_beta_lambda_minus_den\":%lld,\"large_inv_beta_lambda_minus_num\":%lld,",
                (long long)inv_beta_lm.d, (long long)inv_beta_lm.n);
        fprintf(f, "\"large_inv_beta_lambda_plus\":%lld,\"large_lamH\":100,\"large_lambda_minus_den\":%lld,\"large_lambda_minus_num\":%lld,",
                (long long)inv_beta_lp.n, (long long)large_lambda_minus.d, (long long)large_lambda_minus.n);
        fprintf(f, "\"large_lambda_plus\":%lld,\"large_sharp_product\":%lld,\"loose_factor_den\":%lld,\"loose_factor_num\":%lld,\"loose_minors\":",
                (long long)large_lambda_plus.n, (long long)lm_sharp_prod.n, (long long)loose_factor.d, (long long)loose_factor.n);
        emit_list(f, loose_minors, 4);
        fprintf(f, ",\"mu\":%lld,\"muC_minus_DtD_minors\":", (long long)mu);
        emit_list(f, mu_minors, 4);
        fprintf(f, ",\"rank1_B\":%lld,\"rank1_gamma\":%lld,\"rank1_gamma_sq\":%lld,\"rank1_h\":%lld,",
                (long long)rank1_b, (long long)rank1_gamma, (long long)(rank1_gamma * rank1_gamma), (long long)rank1_h);
        fprintf(f, "\"rank1_tr_C_den\":%lld,\"rank1_tr_C_num\":%lld,\"rank1_tr_H\":%lld,\"sharp_factor_den\":%lld,\"sharp_factor_num\":%lld,\"sharp_minors\":",
                (long long)r_tr_c.d, (long long)r_tr_c.n, (long long)r_tr_h, (long long)sharp_factor.d, (long long)sharp_factor.n);
        emit_list(f, sharp_minors, 4);
        fprintf(f, ",\"tr_DCDt_den\":%lld,\"tr_DCDt_num\":%lld,\"tr_DHDt_den\":%lld,\"tr_DHDt_num\":%lld}}\n",
                (long long)tr_dcdt.d, (long long)tr_dcdt.n, (long long)rat_make(tr_dhdt, 1).d, (long long)tr_dhdt);
        if (fclose(f) != 0) {
            fprintf(stderr, "error: failed to close output\n");
            return 1;
        }
    }
    return 0;
}

/* ---- bench kernels in double precision with Cholesky certification ---- */
#define BD 8

static int chol8(const double *a, double *l) {
    int i;
    int j;
    int k;
    for (i = 0; i < BD * BD; i++) {
        l[i] = 0.0;
    }
    for (i = 0; i < BD; i++) {
        for (j = 0; j <= i; j++) {
            double s = a[i * BD + j];
            for (k = 0; k < j; k++) {
                s -= l[i * BD + k] * l[j * BD + k];
            }
            if (i == j) {
                if (s <= 0.0) {
                    return 0;
                }
                l[i * BD + j] = sqrt(s);
            } else {
                l[i * BD + j] = s / l[j * BD + j];
            }
        }
    }
    return 1;
}

static void build_h8(double *h, int variant) {
    int i;
    int j;
    for (i = 0; i < BD; i++) {
        for (j = 0; j < BD; j++) {
            if (i == j) {
                h[i * BD + j] = 5.0 + (double)((i * 7 + variant * 3) % 5);
            } else if ((i + j + variant) % 3 == 0) {
                h[i * BD + j] = 0.5;
            } else {
                h[i * BD + j] = -0.25;
            }
        }
    }
}

static void mat8_mul(const double *a, const double *b, double *out) {
    int i;
    int j;
    int k;
    for (i = 0; i < BD; i++) {
        for (j = 0; j < BD; j++) {
            double s = 0.0;
            for (k = 0; k < BD; k++) {
                s += a[i * BD + k] * b[k * BD + j];
            }
            out[i * BD + j] = s;
        }
    }
}

static void mat8_transpose(const double *a, double *out) {
    int i;
    int j;
    for (i = 0; i < BD; i++) {
        for (j = 0; j < BD; j++) {
            out[j * BD + i] = a[i * BD + j];
        }
    }
}

static double elapsed_sec(struct timespec a, struct timespec b) {
    return (double)(b.tv_sec - a.tv_sec) + (double)(b.tv_nsec - a.tv_nsec) / 1e9;
}

static int whitened_cert_once(int seed, double *mu_out, double *res_out) {
    double h[BD * BD];
    double cmat[BD * BD];
    double delta[BD * BD];
    double dtd[BD * BD];
    double dt[BD * BD];
    double lmat[BD * BD];
    double ymat[BD * BD];
    double wmat[BD * BD];
    double wt[BD * BD];
    double yt[BD * BD];
    double cert[BD * BD];
    double v[BD];
    double w[BD];
    double mu_est = 0.0;
    double beta_b = 0.25 + (double)(seed & 7) * 0.015625;
    int i;
    int j;
    int k;
    int iter;
    double norm;
    build_h8(h, seed & 3);
    for (i = 0; i < BD; i++) {
        for (j = 0; j < BD; j++) {
            cmat[i * BD + j] = (1.0 - beta_b) * h[i * BD + j] + (i == j ? beta_b : 0.0);
            delta[i * BD + j] = (double)(((i * 3 + j * 5 + (seed & 3)) % 4) - 1) * 0.5 + (i == j ? 0.75 : 0.0);
        }
    }
    mat8_transpose(delta, dt);
    mat8_mul(dt, delta, dtd);
    if (!chol8(cmat, lmat)) {
        return 0;
    }
    for (j = 0; j < BD; j++) {
        for (i = 0; i < BD; i++) {
            double s = dtd[i * BD + j];
            for (k = 0; k < i; k++) {
                s -= lmat[i * BD + k] * ymat[k * BD + j];
            }
            ymat[i * BD + j] = s / lmat[i * BD + i];
        }
    }
    mat8_transpose(ymat, yt);
    for (j = 0; j < BD; j++) {
        for (i = 0; i < BD; i++) {
            double s = yt[i * BD + j];
            for (k = 0; k < i; k++) {
                s -= lmat[i * BD + k] * wt[k * BD + j];
            }
            wt[i * BD + j] = s / lmat[i * BD + i];
        }
    }
    mat8_transpose(wt, wmat);
    for (i = 0; i < BD; i++) {
        v[i] = 1.0 + (double)i * 0.125;
    }
    norm = 0.0;
    for (i = 0; i < BD; i++) {
        norm += v[i] * v[i];
    }
    norm = sqrt(norm);
    for (i = 0; i < BD; i++) {
        v[i] /= norm;
    }
    for (iter = 0; iter < 200; iter++) {
        double n2 = 0.0;
        double ray_it = 0.0;
        double res2 = 0.0;
        for (i = 0; i < BD; i++) {
            double s = 0.0;
            for (j = 0; j < BD; j++) {
                s += wmat[i * BD + j] * v[j];
            }
            w[i] = s;
            n2 += s * s;
            ray_it += v[i] * s;
        }
        n2 = sqrt(n2);
        if (n2 == 0.0) {
            break;
        }
        mu_est = ray_it;
        for (i = 0; i < BD; i++) {
            double diff = w[i] - ray_it * v[i];
            res2 += diff * diff;
        }
        for (i = 0; i < BD; i++) {
            v[i] = w[i] / n2;
        }
        if (res2 <= 1e-22) {
            break;
        }
    }
    {
        double wv[BD];
        double ray = 0.0;
        double resid = 0.0;
        for (i = 0; i < BD; i++) {
            double s = 0.0;
            for (j = 0; j < BD; j++) {
                s += wmat[i * BD + j] * v[j];
            }
            wv[i] = s;
            ray += v[i] * s;
        }
        for (i = 0; i < BD; i++) {
            double d = wv[i] - ray * v[i];
            resid += d * d;
        }
        resid = sqrt(resid);
        *res_out = resid;
        mu_est = ray;
        *mu_out = mu_est;
        for (i = 0; i < BD; i++) {
            for (j = 0; j < BD; j++) {
                cert[i * BD + j] = (mu_est + 2.0 * resid + 1e-6) * cmat[i * BD + j] - dtd[i * BD + j];
            }
        }
    }
    {
        double lc[BD * BD];
        return chol8(cert, lc);
    }
}

static int dual_balance_once(int seed) {
    double h1[BD * BD];
    double h2[BD * BD];
    double joint2[BD * BD];
    double m1[BD * BD];
    double m2[BD * BD];
    double lc[BD * BD];
    double a_reg = 0.5 + (double)(seed & 7) * 0.0625;
    int i;
    build_h8(h1, seed & 3);
    build_h8(h2, (seed + 1) & 3);
    for (i = 0; i < BD * BD; i++) {
        int diag = (i % (BD + 1) == 0);
        joint2[i] = h1[i] + h2[i] + (diag ? 2.0 * a_reg : 0.0);
        m1[i] = joint2[i] - h1[i] - (diag ? a_reg : 0.0);
        m2[i] = joint2[i] - h2[i] - (diag ? a_reg : 0.0);
    }
    if (!chol8(m1, lc)) {
        return 0;
    }
    return chol8(m2, lc);
}

static double dmo_eval_once(int seed) {
    double eps = (double)(seed & 7) * 0.015625;
    double ps[4] = {0.5 + eps, 0.25, 0.125, 0.0625};
    double ws[4] = {1.0, 2.0, 1.0, 3.0};
    double s_val = 0.0;
    double p_val = 1.0;
    double k_val;
    int i;
    for (i = 0; i < 4; i++) {
        s_val += ws[i] * ps[i];
        p_val *= pow(ps[i], ws[i]);
    }
    k_val = pow(s_val, 7.0) / (pow(7.0, 7.0) * p_val);
    return k_val;
}

static int run_bench(void) {
    struct timespec t0;
    struct timespec t1;
    double mu = 0.0;
    double resid = 0.0;
    double sink = 0.0;
    int ok_w = 1;
    int ok_d = 1;
    int count_w = 0;
    int count_d = 0;
    int count_m = 0;
    int i;
    if (timespec_get(&t0, TIME_UTC) == 0) {
        fprintf(stderr, "error: timespec_get failed\n");
        return 1;
    }
    for (i = 0; i < 2000; i++) {
        double m_i = 0.0;
        double r_i = 0.0;
        if (!whitened_cert_once(i, &m_i, &r_i)) {
            ok_w = 0;
        }
        if (i == 0) {
            mu = m_i;
            resid = r_i;
        }
        sink += m_i;
        count_w++;
    }
    if (timespec_get(&t1, TIME_UTC) == 0) {
        return 1;
    }
    {
        double el = elapsed_sec(t0, t1);
        double rate = el > 0.0 ? (double)count_w / el : 0.0;
        printf("whitened_rayleigh_mu=%.10f\n", mu);
        printf("whitened_rayleigh_residual=%.10e\n", resid);
        printf("whitened_rayleigh_cholesky_ok=%d\n", ok_w);
        printf("whitened_rayleigh_certs_per_sec=%.1f\n", rate);
    }
    if (timespec_get(&t0, TIME_UTC) == 0) {
        return 1;
    }
    for (i = 0; i < 20000; i++) {
        int res_d = dual_balance_once(i);
        if (!res_d) {
            ok_d = 0;
        }
        sink += (double)res_d;
        count_d++;
    }
    if (timespec_get(&t1, TIME_UTC) == 0) {
        return 1;
    }
    {
        double el = elapsed_sec(t0, t1);
        double rate = el > 0.0 ? (double)count_d / el : 0.0;
        printf("dual_loop_cholesky_ok=%d\n", ok_d);
        printf("dual_loop_balances_per_sec=%.1f\n", rate);
    }
    if (timespec_get(&t0, TIME_UTC) == 0) {
        return 1;
    }
    for (i = 0; i < 200000; i++) {
        sink += dmo_eval_once(i);
        count_m++;
    }
    if (timespec_get(&t1, TIME_UTC) == 0) {
        return 1;
    }
    {
        double el = elapsed_sec(t0, t1);
        double rate = el > 0.0 ? (double)count_m / el : 0.0;
        double kval = dmo_eval_once(0);
        printf("dmo_jensen_gap_K=%.10f\n", kval);
        printf("dmo_evals_per_sec=%.1f\n", rate);
        printf("bench_sink=%.6f\n", sink);
    }
    return (ok_w && ok_d) ? 0 : 1;
}

int main(int argc, char **argv) {
    if (argc == 1) {
        return run_certificate("certificate.json");
    }
    if (argc == 2 && strcmp(argv[1], "--bench") == 0) {
        return run_bench();
    }
    if (argc == 2) {
        return run_certificate(argv[1]);
    }
    fprintf(stderr, "usage: %s [<out_json> | --bench]\n", argv[0]);
    return 2;
}


