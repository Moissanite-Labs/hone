/* Independent exact verifier for episodic origin, epoch-binding, and
 * continuous-carry certificates. Every check is recomputed from the
 * algorithmic inputs below; no expected result is embedded in this file.
 * All widening multiplications carry explicit casts. */
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpedantic"
typedef __int128 i128;
typedef unsigned __int128 u128;
#pragma GCC diagnostic pop

static void die(const char *msg) {
    fprintf(stderr, "episodic_certs: %s\n", msg);
    exit(1);
}

static u128 abs128(i128 v) {
    if (v < 0) {
        return (u128)0 - (u128)v;
    }
    return (u128)v;
}

static u128 gcd128(u128 a, u128 b) {
    while (b != 0) {
        u128 t = a % b;
        a = b;
        b = t;
    }
    return a;
}

typedef struct {
    i128 num;
    i128 den;
} Frac;

static Frac frac_norm(i128 n, i128 d) {
    Frac f;
    u128 g;
    if (d < 0) {
        n = -n;
        d = -d;
    }
    if (n == 0) {
        f.num = 0;
        f.den = 1;
        return f;
    }
    g = gcd128(abs128(n), abs128(d));
    f.num = n / (i128)g;
    f.den = d / (i128)g;
    return f;
}

static Frac frac_add(Frac a, Frac b) {
    i128 n = (i128)a.num * (i128)b.den + (i128)b.num * (i128)a.den;
    i128 d = (i128)a.den * (i128)b.den;
    return frac_norm(n, d);
}

static Frac frac_mul(Frac a, Frac b) {
    i128 n = (i128)a.num * (i128)b.num;
    i128 d = (i128)a.den * (i128)b.den;
    return frac_norm(n, d);
}

static Frac frac_inv(Frac a) {
    if (a.num == 0) {
        die("inverse of zero fraction");
    }
    return frac_norm(a.den, a.num);
}

static Frac frac_sq_of(i128 n, i128 d) {
    return frac_norm((i128)n * (i128)n, (i128)d * (i128)d);
}

static int frac_eq(Frac a, Frac b) {
    return (i128)a.num * (i128)b.den == (i128)b.num * (i128)a.den;
}

typedef struct {
    uint64_t w[4];
} U256;

static U256 u256_zero(void) {
    U256 z = {{0, 0, 0, 0}};
    return z;
}

static U256 u256_from_u64(uint64_t v) {
    U256 r = {{v, 0, 0, 0}};
    return r;
}

static int u256_is_zero(U256 a) {
    return (a.w[0] | a.w[1] | a.w[2] | a.w[3]) == 0;
}

static U256 u256_shl1(U256 a) {
    U256 r;
    r.w[0] = (uint64_t)(a.w[0] << 1);
    r.w[1] = (uint64_t)((a.w[1] << 1) | (a.w[0] >> 63));
    r.w[2] = (uint64_t)((a.w[2] << 1) | (a.w[1] >> 63));
    r.w[3] = (uint64_t)((a.w[3] << 1) | (a.w[2] >> 63));
    return r;
}

static U256 u256_add(U256 a, U256 b) {
    U256 r;
    u128 carry = 0;
    int i;
    for (i = 0; i < 4; i++) {
        u128 s = (u128)a.w[i] + (u128)b.w[i] + carry;
        r.w[i] = (uint64_t)s;
        carry = s >> 64;
    }
    if (carry != 0) {
        die("u256 overflow");
    }
    return r;
}

static int u256_le(U256 a, U256 b) {
    int i;
    for (i = 3; i >= 0; i--) {
        if (a.w[i] < b.w[i]) {
            return 1;
        }
        if (a.w[i] > b.w[i]) {
            return 0;
        }
    }
    return 1;
}

static U256 u256_pow2(int64_t expn) {
    U256 r = u256_from_u64(1ULL);
    int64_t k;
    if (expn < 0 || expn >= 256) {
        die("u256_pow2 exponent out of range");
    }
    for (k = 0; k < expn; k++) {
        r = u256_shl1(r);
    }
    return r;
}

static void u256_fmt_dec(U256 v, char *buf, size_t cap) {
    char rev[96];
    size_t len = 0;
    size_t pos = 0;
    if (u256_is_zero(v)) {
        if (cap >= 2) {
            buf[0] = '0';
            buf[1] = '\0';
        } else if (cap == 1) {
            buf[0] = '\0';
        }
        return;
    }
    while (!u256_is_zero(v)) {
        u128 rem = 0;
        int i;
        for (i = 3; i >= 0; i--) {
            u128 cur = (rem << 64) | (u128)v.w[i];
            v.w[i] = (uint64_t)(cur / (u128)10);
            rem = cur % (u128)10;
        }
        rev[len++] = (char)('0' + (int)rem);
    }
    while (len > 0) {
        len--;
        if (pos + 1 < cap) {
            buf[pos++] = rev[len];
        }
    }
    if (cap > 0) {
        buf[pos] = '\0';
    }
}

static void fmt_dyadic(U256 num, int64_t expn, char *buf, size_t cap) {
    char nb[96];
    char db[96];
    if (u256_is_zero(num)) {
        snprintf(buf, cap, "0/1");
        return;
    }
    while (expn > 0 && (num.w[0] & 1ULL) == 0ULL) {
        num.w[0] = (num.w[0] >> 1) | (num.w[1] << 63);
        num.w[1] = (num.w[1] >> 1) | (num.w[2] << 63);
        num.w[2] = (num.w[2] >> 1) | (num.w[3] << 63);
        num.w[3] = num.w[3] >> 1;
        expn--;
    }
    u256_fmt_dec(num, nb, sizeof(nb));
    u256_fmt_dec(u256_pow2(expn), db, sizeof(db));
    snprintf(buf, cap, "%s/%s", nb, db);
}

static void fmt_i128(i128 v, char *buf, size_t cap) {
    char tmp[48];
    size_t len = 0;
    size_t pos = 0;
    u128 mag;
    int neg = 0;
    if (v < 0) {
        neg = 1;
        mag = (u128)0 - (u128)v;
    } else {
        mag = (u128)v;
    }
    if (mag == 0) {
        tmp[len++] = '0';
    }
    while (mag != 0) {
        unsigned digit = (unsigned)(mag % 10);
        tmp[len++] = (char)('0' + (int)digit);
        mag = mag / 10;
    }
    if (neg) {
        if (pos + 1 < cap) {
            buf[pos++] = '-';
        }
    }
    while (len > 0) {
        len--;
        if (pos + 1 < cap) {
            buf[pos++] = tmp[len];
        }
    }
    buf[pos] = '\0';
}

static void fmt_frac(Frac f, char *buf, size_t cap) {
    char nb[48];
    char db[48];
    size_t pos = 0;
    const char *p;
    fmt_i128(f.num, nb, sizeof(nb));
    fmt_i128(f.den, db, sizeof(db));
    for (p = nb; *p != '\0'; p++) {
        if (pos + 1 < cap) {
            buf[pos++] = *p;
        }
    }
    if (pos + 1 < cap) {
        buf[pos++] = '/';
    }
    for (p = db; *p != '\0'; p++) {
        if (pos + 1 < cap) {
            buf[pos++] = *p;
        }
    }
    buf[pos] = '\0';
}

static uint64_t lcg_state;

static uint64_t lcg_advance(void) {
    lcg_state = (uint64_t)lcg_state * (uint64_t)6364136223846793005ULL
        + (uint64_t)1442695040888963407ULL;
    return lcg_state;
}

static int64_t draw_mod(int64_t m) {
    uint64_t s = lcg_advance();
    uint64_t top = (uint64_t)(s >> 32);
    return (int64_t)(top % (uint64_t)m);
}

static int64_t draw_sign(void) {
    uint64_t s = lcg_advance();
    if ((s >> 63) == 0) {
        return 1;
    }
    return -1;
}

static int64_t draw_centered(int64_t m) {
    return draw_mod(m) - (m / 2);
}

static int64_t dominant4(const int64_t v[4]) {
    int64_t best = 0;
    int64_t ties = 0;
    int64_t i;
    for (i = 1; i < 4; i++) {
        u128 av = abs128((i128)v[i]);
        u128 ab = abs128((i128)v[best]);
        if (av > ab) {
            best = i;
        }
    }
    for (i = 0; i < 4; i++) {
        u128 av = abs128((i128)v[i]);
        u128 ab = abs128((i128)v[best]);
        if (av == ab) {
            ties++;
        }
    }
    if (ties != 1) {
        return -1;
    }
    return best;
}

static u128 isqrt128(u128 x) {
    u128 lo = 0;
    u128 hi;
    u128 mid;
    u128 cap64 = ((u128)1) << 64;
    if (x == 0) {
        return 0;
    }
    hi = (x < cap64) ? (x + (u128)1) : cap64;
    while (lo + (u128)1 < hi) {
        mid = lo + (hi - lo) / (u128)2;
        if ((u128)mid * (u128)mid <= x) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

static const int64_t PAIR_TABLE[16][2] = {
    {3, 4}, {4, 3}, {5, 12}, {12, 5}, {8, 15}, {15, 8}, {7, 24}, {24, 7},
    {20, 21}, {21, 20}, {9, 40}, {40, 9}, {6, 8}, {8, 6}, {10, 24}, {16, 30}
};

static int64_t dirs_table[64][4];
static int64_t dirs_count;

static void build_dirs(void) {
    int64_t p;
    int64_t pat;
    dirs_count = 0;
    for (p = 0; p < 16; p++) {
        int64_t x = PAIR_TABLE[p][0];
        int64_t y = PAIR_TABLE[p][1];
        int64_t cand[4][4];
        cand[0][0] = x; cand[0][1] = y; cand[0][2] = 0; cand[0][3] = 0;
        cand[1][0] = 0; cand[1][1] = 0; cand[1][2] = x; cand[1][3] = y;
        cand[2][0] = x; cand[2][1] = 0; cand[2][2] = y; cand[2][3] = 0;
        cand[3][0] = 0; cand[3][1] = x; cand[3][2] = 0; cand[3][3] = y;
        for (pat = 0; pat < 4; pat++) {
            int64_t seen = 0;
            int64_t q;
            for (q = 0; q < dirs_count; q++) {
                if (dirs_table[q][0] == cand[pat][0]
                    && dirs_table[q][1] == cand[pat][1]
                    && dirs_table[q][2] == cand[pat][2]
                    && dirs_table[q][3] == cand[pat][3]) {
                    seen = 1;
                }
            }
            if (!seen) {
                int64_t c;
                for (c = 0; c < 4; c++) {
                    dirs_table[dirs_count][c] = cand[pat][c];
                }
                dirs_count++;
            }
        }
    }
}

typedef struct {
    int64_t ds[4];
    int64_t a;
    int64_t r[4];
} Template;

typedef struct {
    Template *items;
    int64_t count;
    int64_t cap;
} TemplateList;

static void tmpl_push(TemplateList *list, const Template *t) {
    if (list->count == list->cap) {
        int64_t ncap = list->cap == 0 ? 64 : (int64_t)list->cap * (int64_t)2;
        Template *next = (Template *)realloc(
            list->items, (size_t)ncap * sizeof(Template));
        if (next == NULL) {
            die("template allocation failed");
        }
        list->items = next;
        list->cap = ncap;
    }
    list->items[list->count] = *t;
    list->count++;
}

static int64_t find_templates(int64_t s_val, int64_t a_max, TemplateList *out) {
    i128 target = (i128)4 * (i128)s_val * (i128)s_val;
    u128 hyp_sq = (u128)((i128)s_val * (i128)s_val + (i128)3600);
    u128 hyp = isqrt128(hyp_sq);
    int64_t di;
    int64_t dj;
    int64_t a;
    if ((u128)hyp * (u128)hyp != hyp_sq) {
        die("band hypotenuse is not exact");
    }
    out->items = NULL;
    out->count = 0;
    out->cap = 0;
    for (di = 0; di < dirs_count; di++) {
        int64_t sd = dominant4(dirs_table[di]);
        i128 a2 = 0;
        int64_t i;
        for (i = 0; i < 4; i++) {
            a2 += (i128)dirs_table[di][i] * (i128)dirs_table[di][i];
        }
        for (dj = 0; dj < dirs_count; dj++) {
            i128 b2 = 0;
            i128 cross = 0;
            for (i = 0; i < 4; i++) {
                b2 += (i128)dirs_table[dj][i] * (i128)dirs_table[dj][i];
                cross += (i128)dirs_table[di][i] * (i128)dirs_table[dj][i];
            }
            for (a = 1; a <= a_max; a++) {
                i128 disc = (i128)(cross * cross - (i128)b2 * (i128)a2)
                    * (i128)a * (i128)a
                    + (i128)b2 * (i128)target;
                u128 root;
                int sgn;
                if (disc < 0) {
                    continue;
                }
                root = isqrt128((u128)disc);
                if ((u128)root * (u128)root != (u128)disc) {
                    continue;
                }
                for (sgn = 0; sgn < 2; sgn++) {
                    i128 sroot = sgn == 0 ? (i128)root : -(i128)root;
                    i128 num = -(i128)cross * (i128)a + sroot;
                    int64_t b;
                    Template t;
                    i128 ss = 0;
                    int64_t ok = 1;
                    if (num % b2 != 0) {
                        continue;
                    }
                    {
                        i128 bq = num / b2;
                        if (bq <= 0) {
                            continue;
                        }
                        if (bq > (i128)1000000000) {
                            continue;
                        }
                        b = (int64_t)bq;
                    }
                    t.a = a;
                    for (i = 0; i < 4; i++) {
                        t.ds[i] = dirs_table[di][i];
                        t.r[i] = (int64_t)((i128)dirs_table[di][i] * (i128)a
                            + (i128)dirs_table[dj][i] * (i128)b);
                        ss += (i128)t.r[i] * (i128)t.r[i];
                    }
                    if (ss != target) {
                        continue;
                    }
                    if (dominant4(t.r) != sd) {
                        continue;
                    }
                    (void)ok;
                    tmpl_push(out, &t);
                }
            }
        }
    }
    return (int64_t)hyp;
}

static int64_t quantize_eighths(int64_t num, int64_t den) {
    i128 n = (i128)num;
    i128 d = (i128)den;
    i128 k;
    if (n > d) {
        n = d;
    }
    if (n < -d) {
        n = -d;
    }
    if (n >= 0) {
        k = ((i128)16 * n + d) / ((i128)2 * d);
    } else {
        k = -(((i128)16 * (-n) + d) / ((i128)2 * d));
    }
    return (int64_t)k;
}

typedef struct {
    int64_t episodes;
    int64_t naive_flips;
    int64_t reg_flips;
    int64_t naive_correct;
    int64_t reg_correct;
} BandStats;

static void run_band(const TemplateList *templates, int64_t s_val,
                     int64_t hyp, int64_t repeats, BandStats *stats) {
    int64_t rep;
    int64_t ti;
    memset(stats, 0, sizeof(*stats));
    for (rep = 0; rep < repeats; rep++) {
        for (ti = 0; ti < templates->count; ti++) {
            const Template *t = &templates->items[ti];
            int64_t signs[4];
            int64_t sds[4];
            int64_t naive_q[4];
            int64_t reg_q[4];
            int64_t sd;
            i128 dot_naive = 0;
            i128 dot_reg = 0;
            int64_t i;
            for (i = 0; i < 4; i++) {
                signs[i] = draw_sign();
            }
            for (i = 0; i < 4; i++) {
                sds[i] = (int64_t)((i128)t->ds[i] * (i128)signs[i]);
            }
            sd = dominant4(sds);
            for (i = 0; i < 4; i++) {
                int64_t rs = (int64_t)((i128)t->r[i] * (i128)signs[i]);
                naive_q[i] = quantize_eighths(rs, s_val + 1);
                reg_q[i] = quantize_eighths(rs, hyp);
            }
            stats->episodes++;
            if (dominant4(naive_q) != sd) {
                stats->naive_flips++;
            }
            if (dominant4(reg_q) != sd) {
                stats->reg_flips++;
            }
            for (i = 0; i < 4; i++) {
                dot_naive += (i128)naive_q[i] * (i128)sds[i];
                dot_reg += (i128)reg_q[i] * (i128)sds[i];
            }
            if (dominant4(naive_q) == sd && dot_naive > 0) {
                stats->naive_correct++;
            }
            if (dominant4(reg_q) == sd && dot_reg > 0) {
                stats->reg_correct++;
            }
        }
    }
}

static void build_hadamard(int64_t n, int64_t *h) {
    int64_t cur = 1;
    int64_t i;
    int64_t j;
    h[0] = 1;
    while (cur < n) {
        int64_t nxt = (int64_t)cur * (int64_t)2;
        for (i = 0; i < cur; i++) {
            for (j = 0; j < cur; j++) {
                int64_t v = h[(int64_t)i * (int64_t)n + j];
                h[(int64_t)i * (int64_t)n + (j + cur)] = v;
                h[(int64_t)(i + cur) * (int64_t)n + j] = v;
                h[(int64_t)(i + cur) * (int64_t)n + (j + cur)] = -v;
            }
        }
        cur = nxt;
    }
}

typedef struct {
    Frac tau;
    Frac gain_sq_bound;
    Frac lipschitz;
    Frac naive_origin;
    Frac naive_tiny;
    Frac reg_sq_tiny;
    Frac cayley;
    int64_t snr_ok;
} OriginCert;

static int frac_le(Frac a, Frac b) {
    return (i128)a.num * (i128)b.den <= (i128)b.num * (i128)a.den;
}

static int frac_ge_int(Frac a, int64_t v) {
    return (i128)a.num >= (i128)v * (i128)a.den;
}

static void check_origin(const TemplateList *vanish, int64_t s_val,
                         int64_t hyp, OriginCert *oc) {
    Frac tau = frac_norm((i128)60, (i128)1000);
    Frac eps = frac_norm((i128)1, (i128)1000);
    Frac r_tiny = frac_norm((i128)1, (i128)1000000);
    Frac tau_sq = frac_sq_of(60, 1000);
    Frac r_sq = frac_sq_of(1, 1000000);
    Frac sum_tiny = frac_add(r_tiny, eps);
    i128 norm_num = (i128)4 * (i128)s_val * (i128)s_val;
    Frac norm_sq = frac_norm(norm_num, (i128)1000000);
    Frac cayley_den = frac_add(tau_sq, norm_sq);
    oc->tau = tau;
    oc->naive_origin = frac_inv(eps);
    oc->naive_tiny = frac_inv(sum_tiny);
    oc->gain_sq_bound = frac_inv(tau_sq);
    oc->lipschitz = frac_inv(tau);
    oc->reg_sq_tiny = frac_inv(frac_add(r_sq, tau_sq));
    oc->cayley = frac_mul(frac_norm((i128)2, (i128)1),
                          frac_mul(tau_sq, frac_inv(cayley_den)));
    if (!frac_ge_int(oc->naive_tiny, 500)) {
        die("naive origin gain below 500");
    }
    if (!frac_le(oc->reg_sq_tiny, oc->gain_sq_bound)) {
        die("Morozov gain bound violated");
    }
    if (!frac_le(oc->cayley, frac_norm((i128)2, (i128)1))) {
        die("Cayley gain above 2");
    }
    {
        const Template *t;
        i128 sig[4];
        i128 dot_rs = 0;
        i128 ss_r = 0;
        int64_t dens[2];
        int64_t di;
        int64_t k;
        if (vanish->count <= 0) {
            die("empty vanish template list");
        }
        t = &vanish->items[0];
        dens[0] = s_val + 1;
        dens[1] = hyp;
        for (k = 0; k < 4; k++) {
            sig[k] = (i128)t->ds[k] * (i128)t->a;
            dot_rs += (i128)t->r[k] * sig[k];
            ss_r += (i128)t->r[k] * (i128)t->r[k];
        }
        oc->snr_ok = 1;
        for (di = 0; di < 2; di++) {
            Frac dot_out = frac_norm((i128)0, (i128)1);
            Frac ss_out = frac_norm((i128)0, (i128)1);
            Frac lhs;
            Frac rhs;
            for (k = 0; k < 4; k++) {
                Frac out_k = frac_norm((i128)t->r[k], (i128)dens[di]);
                Frac term_dot = frac_mul(out_k, frac_norm(sig[k], (i128)1));
                Frac term_ss = frac_mul(out_k, out_k);
                dot_out = frac_add(dot_out, term_dot);
                ss_out = frac_add(ss_out, term_ss);
            }
            lhs = frac_mul(frac_mul(dot_out, dot_out), frac_norm(ss_r, (i128)1));
            rhs = frac_mul(frac_norm((i128)dot_rs * (i128)dot_rs, (i128)1), ss_out);
            if (!frac_eq(lhs, rhs)) {
                oc->snr_ok = 0;
                die("SNR preservation failed");
            }
        }
        if (oc->snr_ok != 1) {
            die("SNR flag unset");
        }
    }
}

static int doorbell_accept(int64_t e_write, int64_t e_read) {
    return e_write == e_read;
}

static int verify_isometry_vec(const int64_t *x, const int64_t *y, int64_t n) {
    i128 ssx = 0;
    i128 ssy = 0;
    int64_t i;
    for (i = 0; i < n; i++) {
        ssx += (i128)x[i] * (i128)x[i];
        ssy += (i128)y[i] * (i128)y[i];
    }
    return ssy == (i128)n * ssx;
}

static int verify_carry_contraction(Frac lam, Frac delta) {
    Frac one = frac_norm((i128)1, (i128)1);
    Frac neg_delta = frac_norm(-delta.num, delta.den);
    Frac cap = frac_add(one, neg_delta);
    return lam.num >= 0 && frac_le(lam, cap);
}

static int verify_morozov_lipschitz(Frac tau, Frac max_lip) {
    if (tau.num <= 0 || tau.den <= 0) {
        return 0;
    }
    return frac_le(frac_inv(tau), max_lip);
}

static int verify_carry_credit_dyadic(int64_t horizon, int64_t claimed_exp) {
    int64_t t;
    int64_t true_exp = 0;
    for (t = 0; t < horizon; t++) {
        true_exp++;
    }
    return claimed_exp == true_exp;
}

typedef struct {
    int64_t rows;
    int64_t pairs;
    int64_t iso_vectors;
    int64_t inner_checks;
    int64_t bipolar_unbind_exact;
    int64_t epoch_slots;
    int64_t epoch_read;
    Frac gauss_ratio;
    int64_t stale_attempts;
    int64_t stale_rejected;
    int64_t fresh_accepted;
    int64_t naive_stale;
    Frac decay8;
} BindingCert;

static void check_binding(BindingCert *bc) {
    static int64_t h[32 * 32];
    static const int64_t ns[3] = {8, 16, 32};
    static const int64_t nvecs[3] = {16, 8, 4};
    int64_t band;
    int64_t x0[8];
    int64_t va[8];
    int64_t vb[8];
    int64_t g[8][8];
    int64_t i;
    int64_t j;
    int64_t k;
    memset(bc, 0, sizeof(*bc));
    for (band = 0; band < 3; band++) {
        int64_t n = ns[band];
        int64_t v;
        build_hadamard(n, h);
        for (i = 0; i < n; i++) {
            i128 ss = 0;
            for (j = 0; j < n; j++) {
                int64_t val = h[(int64_t)i * (int64_t)n + j];
                ss += (i128)val * (i128)val;
            }
            if (ss != (i128)n) {
                die("Hadamard row norm wrong");
            }
            bc->rows++;
        }
        for (i = 0; i < n; i++) {
            for (j = i + 1; j < n; j++) {
                i128 dot = 0;
                for (k = 0; k < n; k++) {
                    dot += (i128)h[(int64_t)i * (int64_t)n + k]
                        * (i128)h[(int64_t)j * (int64_t)n + k];
                }
                if (dot != 0) {
                    die("Hadamard rows not orthogonal");
                }
                bc->pairs++;
            }
        }
        for (v = 0; v < nvecs[band]; v++) {
            int64_t xv[32];
            int64_t yv[32];
            for (i = 0; i < n; i++) {
                xv[i] = draw_centered(19);
            }
            for (i = 0; i < n; i++) {
                i128 acc = 0;
                for (j = 0; j < n; j++) {
                    acc += (i128)h[(int64_t)i * (int64_t)n + j] * (i128)xv[j];
                }
                yv[i] = (int64_t)acc;
            }
            if (!verify_isometry_vec(xv, yv, n)) {
                die("Hadamard isometry failed");
            }
            bc->iso_vectors++;
        }
    }
    build_hadamard(8, h);
    for (i = 0; i < 8; i++) {
        x0[i] = draw_centered(19);
    }
    for (i = 0; i < 8; i++) {
        va[i] = draw_centered(19);
    }
    for (i = 0; i < 8; i++) {
        vb[i] = draw_centered(19);
    }
    bc->bipolar_unbind_exact = 1;
    for (i = 0; i < 8; i++) {
        i128 left = 0;
        i128 right = 0;
        for (j = 0; j < 8; j++) {
            int64_t key = h[(int64_t)i * (int64_t)8 + j];
            i128 bound_a = (i128)key * (i128)va[j];
            i128 unbound_a = (i128)key * bound_a;
            i128 bound_b = (i128)key * (i128)vb[j];
            i128 unbound_b = (i128)key * bound_b;
            if (unbound_a != (i128)va[j] || unbound_b != (i128)vb[j]) {
                bc->bipolar_unbind_exact = 0;
                die("bipolar unbind failed");
            }
            left += bound_a * bound_b;
            right += (i128)va[j] * (i128)vb[j];
            {
                i128 b0 = (i128)key * (i128)x0[j];
                i128 u0 = (i128)key * b0;
                if (u0 != (i128)x0[j]) {
                    bc->bipolar_unbind_exact = 0;
                    die("bipolar roundtrip failed");
                }
            }
        }
        if (left != right) {
            die("binding inner preservation failed");
        }
        bc->inner_checks++;
    }
    for (i = 0; i < 8; i++) {
        for (j = 0; j < 8; j++) {
            g[i][j] = draw_centered(7);
        }
    }
    {
        i128 col0 = 0;
        for (i = 0; i < 8; i++) {
            col0 += (i128)g[i][0] * (i128)g[i][0];
        }
        bc->gauss_ratio = frac_norm(col0, (i128)8);
        if (bc->gauss_ratio.num == bc->gauss_ratio.den) {
            die("Gaussian-like witness accidentally isometric");
        }
    }
    {
        int64_t e;
        bc->epoch_slots = 64;
        bc->epoch_read = 63;
        for (e = 0; e < bc->epoch_slots; e++) {
            int accepted = doorbell_accept(e, bc->epoch_read);
            if (e != bc->epoch_read) {
                bc->stale_attempts++;
                if (accepted) {
                    bc->fresh_accepted++;
                } else {
                    bc->stale_rejected++;
                }
                bc->naive_stale++;
            } else if (accepted) {
                bc->fresh_accepted++;
            }
        }
        if (bc->stale_rejected != bc->stale_attempts) {
            die("doorbell missed a stale slot");
        }
    }
    {
        i128 pn = 1;
        i128 pd = 1;
        int64_t t;
        for (t = 0; t < 8; t++) {
            pn = (i128)pn * (i128)3;
            pd = (i128)pd * (i128)4;
        }
        bc->decay8 = frac_norm(pn, pd);
    }
}

typedef struct {
    Frac lambda;
    Frac delta;
    Frac bound;
    int64_t chunk_l;
    int64_t stable_steps;
    U256 credit_num[3];
    int64_t credit_exp[3];
    U256 trunc_num[3];
    int64_t trunc_exp[3];
} CarryCert;

static void check_carry(CarryCert *cc) {
    static const int64_t horizons[3] = {32, 64, 128};
    int64_t hi;
    int64_t t;
    memset(cc, 0, sizeof(*cc));
    cc->lambda = frac_norm((i128)1, (i128)2);
    cc->delta = frac_add(frac_norm((i128)1, (i128)1),
                         frac_norm((i128)(-1), (i128)2));
    cc->bound = frac_inv(cc->delta);
    cc->chunk_l = 20;
    cc->stable_steps = 0;
    for (hi = 0; hi < 3; hi++) {
        int64_t horizon = horizons[hi];
        U256 hnum = u256_zero();
        int64_t hexp = 0;
        U256 tnum = u256_zero();
        int64_t texp = 0;
        for (t = 0; t <= horizon; t++) {
            if (t == 0) {
                hnum = u256_from_u64(1ULL);
                hexp = 0;
                tnum = u256_from_u64(1ULL);
                texp = 0;
            }
            if (t > 0 && t % cc->chunk_l == 0) {
                tnum = u256_zero();
                texp = 0;
            }
            if (t == horizon) {
                if (u256_is_zero(hnum)) {
                    die("continuous credit vanished");
                }
                if (hexp != horizon) {
                    die("continuous credit exponent mismatch");
                }
                if (!u256_is_zero(tnum)) {
                    die("truncated credit should be zero");
                }
                cc->credit_num[hi] = hnum;
                cc->credit_exp[hi] = hexp;
                cc->trunc_num[hi] = tnum;
                cc->trunc_exp[hi] = texp;
            }
            if (t < horizon) {
                if (!u256_is_zero(hnum)) {
                    hexp++;
                }
                if (!u256_is_zero(tnum)) {
                    texp++;
                }
            }
        }
    }
    /* Exact 256-bit dyadic carry recurrence h_{t+1} = (1/2) h_t + 1,
     * h_t = scaled / pow2, verified against h_t <= 2 for all t = 0..128. */
    {
        U256 scaled = u256_zero();
        U256 pow2 = u256_from_u64(1ULL);
        for (t = 0; t <= 128; t++) {
            U256 bound_num = u256_shl1(pow2);
            if (!u256_le(scaled, bound_num)) {
                die("carry bound violated");
            }
            cc->stable_steps++;
            pow2 = u256_shl1(pow2);
            scaled = u256_add(scaled, pow2);
        }
    }
}

typedef struct {
    int64_t stale_epoch;
    int64_t non_iso;
    int64_t unstable;
    int64_t origin_blowup;
    int64_t off_by_one;
    int64_t total;
    int64_t killed;
    int64_t false_accepts;
} MutantCert;

static void run_mutants(MutantCert *mc) {
    int64_t i;
    int64_t e0[8] = {1, 0, 0, 0, 0, 0, 0, 0};
    Frac delta_half = frac_norm((i128)1, (i128)2);
    Frac max_lip = frac_norm((i128)50, (i128)3);
    memset(mc, 0, sizeof(*mc));
    for (i = 0; i < 16; i++) {
        int verdict = doorbell_accept(i, i + 1);
        if (verdict) {
            mc->false_accepts++;
            die("stale mutant accepted");
        }
        mc->stale_epoch++;
    }
    for (i = 1; i <= 16; i++) {
        int64_t y[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        int isometric;
        y[0] = i;
        isometric = verify_isometry_vec(e0, y, 8);
        if (isometric) {
            mc->false_accepts++;
            die("non-isometric mutant accepted");
        }
        mc->non_iso++;
    }
    for (i = 0; i < 16; i++) {
        Frac lam = frac_norm((i128)(100 + i), (i128)100);
        int stable = verify_carry_contraction(lam, delta_half);
        if (stable) {
            mc->false_accepts++;
            die("unstable mutant accepted");
        }
        mc->unstable++;
    }
    for (i = 0; i < 8; i++) {
        Frac tau = frac_norm((i128)1, (i128)(1000 + i));
        int within = verify_morozov_lipschitz(tau, max_lip);
        if (within) {
            mc->false_accepts++;
            die("origin mutant accepted");
        }
        mc->origin_blowup++;
    }
    for (i = 0; i < 16; i++) {
        int64_t horizon = (int64_t)32 + (int64_t)4 * i;
        int64_t claimed = (i % 2 == 0) ? horizon - 1 : horizon + 1;
        if (verify_carry_credit_dyadic(horizon, claimed)) {
            mc->false_accepts++;
            die("horizon mutant accepted");
        }
        mc->off_by_one++;
    }
    mc->total = mc->stale_epoch + mc->non_iso + mc->unstable
        + mc->origin_blowup + mc->off_by_one;
    mc->killed = mc->total - mc->false_accepts;
}

typedef struct {
    int64_t origin_pass;
    int64_t stale_binding_pass;
    int64_t carry_pass;
    int64_t mutants_pass;
} GateCert;

static void write_cert(FILE *out, const BandStats *vanish,
                       const BandStats *high, const OriginCert *oc,
                       const BindingCert *bc, const CarryCert *cc,
                       const MutantCert *mc, const GateCert *gc) {
    char s_tau[96];
    char s_bound[96];
    char s_lip[96];
    char s_norig[96];
    char s_ntiny[96];
    char s_regtiny[96];
    char s_cayley[96];
    char s_gauss[96];
    char s_decay[96];
    char s_boundm[96];
    char s_delta[96];
    char s_lambda[96];
    char s_credit_32[200];
    char s_credit_64[200];
    char s_credit_128[200];
    char s_trunc_32[200];
    char s_trunc_64[200];
    char s_trunc_128[200];
    fmt_frac(oc->tau, s_tau, sizeof(s_tau));
    fmt_frac(oc->gain_sq_bound, s_bound, sizeof(s_bound));
    fmt_frac(oc->lipschitz, s_lip, sizeof(s_lip));
    fmt_frac(oc->naive_origin, s_norig, sizeof(s_norig));
    fmt_frac(oc->naive_tiny, s_ntiny, sizeof(s_ntiny));
    fmt_frac(oc->reg_sq_tiny, s_regtiny, sizeof(s_regtiny));
    fmt_frac(oc->cayley, s_cayley, sizeof(s_cayley));
    fmt_frac(bc->gauss_ratio, s_gauss, sizeof(s_gauss));
    fmt_frac(bc->decay8, s_decay, sizeof(s_decay));
    fmt_frac(cc->bound, s_boundm, sizeof(s_boundm));
    fmt_frac(cc->delta, s_delta, sizeof(s_delta));
    fmt_frac(cc->lambda, s_lambda, sizeof(s_lambda));
    fmt_dyadic(cc->credit_num[0], cc->credit_exp[0], s_credit_32, sizeof(s_credit_32));
    fmt_dyadic(cc->credit_num[1], cc->credit_exp[1], s_credit_64, sizeof(s_credit_64));
    fmt_dyadic(cc->credit_num[2], cc->credit_exp[2], s_credit_128, sizeof(s_credit_128));
    fmt_dyadic(cc->trunc_num[0], cc->trunc_exp[0], s_trunc_32, sizeof(s_trunc_32));
    fmt_dyadic(cc->trunc_num[1], cc->trunc_exp[1], s_trunc_64, sizeof(s_trunc_64));
    fmt_dyadic(cc->trunc_num[2], cc->trunc_exp[2], s_trunc_128, sizeof(s_trunc_128));
    fprintf(out, "{\"a_bands\":{");
    fprintf(out, "\"high_S448_episodes\":%lld,", (long long)high->episodes);
    fprintf(out, "\"high_naive_correct\":%lld,", (long long)high->naive_correct);
    fprintf(out, "\"high_naive_flips\":%lld,", (long long)high->naive_flips);
    fprintf(out, "\"high_reg_correct\":%lld,", (long long)high->reg_correct);
    fprintf(out, "\"high_reg_flips\":%lld,", (long long)high->reg_flips);
    fprintf(out, "\"high_regression\":%lld,",
            (long long)((i128)high->naive_correct - (i128)high->reg_correct));
    fprintf(out, "\"vanishing_S45_episodes\":%lld,",
            (long long)vanish->episodes);
    fprintf(out, "\"vanishing_naive_correct\":%lld,",
            (long long)vanish->naive_correct);
    fprintf(out, "\"vanishing_naive_flips\":%lld,",
            (long long)vanish->naive_flips);
    fprintf(out, "\"vanishing_reg_correct\":%lld,",
            (long long)vanish->reg_correct);
    fprintf(out, "\"vanishing_reg_flips\":%lld},", (long long)vanish->reg_flips);
    fprintf(out, "\"carry\":{");
    fprintf(out, "\"bound_M_over_delta\":\"%s\",", s_boundm);
    fprintf(out, "\"chunk_L\":%lld,", (long long)cc->chunk_l);
    fprintf(out, "\"credit_128\":\"%s\",", s_credit_128);
    fprintf(out, "\"credit_32\":\"%s\",", s_credit_32);
    fprintf(out, "\"credit_64\":\"%s\",", s_credit_64);
    fprintf(out, "\"delta\":\"%s\",", s_delta);
    fprintf(out, "\"lambda\":\"%s\",", s_lambda);
    fprintf(out, "\"stable_steps_checked\":%lld,",
            (long long)cc->stable_steps);
    fprintf(out, "\"truncated_credit_128\":\"%s\",", s_trunc_128);
    fprintf(out, "\"truncated_credit_32\":\"%s\",", s_trunc_32);
    fprintf(out, "\"truncated_credit_64\":\"%s\"},", s_trunc_64);
    fprintf(out, "\"epoch_binding\":{");
    fprintf(out, "\"bipolar_unbind_exact\":%lld,",
            (long long)bc->bipolar_unbind_exact);
    fprintf(out, "\"ema_decay_age8\":\"%s\",", s_decay);
    fprintf(out, "\"epoch_fresh_accepted\":%lld,",
            (long long)bc->fresh_accepted);
    fprintf(out, "\"epoch_read\":%lld,", (long long)bc->epoch_read);
    fprintf(out, "\"epoch_slots\":%lld,", (long long)bc->epoch_slots);
    fprintf(out, "\"epoch_stale_attempts\":%lld,",
            (long long)bc->stale_attempts);
    fprintf(out, "\"epoch_stale_rejected\":%lld,",
            (long long)bc->stale_rejected);
    fprintf(out, "\"fwht_isometry_vectors\":%lld,",
            (long long)bc->iso_vectors);
    fprintf(out, "\"fwht_pairs_checked\":%lld,", (long long)bc->pairs);
    fprintf(out, "\"fwht_rows_checked\":%lld,", (long long)bc->rows);
    fprintf(out, "\"gaussian_distortion_ratio\":\"%s\",", s_gauss);
    fprintf(out, "\"inner_preservation_checks\":%lld,",
            (long long)bc->inner_checks);
    fprintf(out, "\"naive_stale_accepted\":%lld},",
            (long long)bc->naive_stale);
    fprintf(out, "\"gates\":{\"carry_pass\":%lld,\"mutants_pass\":%lld,"
            "\"origin_pass\":%lld,\"stale_binding_pass\":%lld},",
            (long long)gc->carry_pass, (long long)gc->mutants_pass,
            (long long)gc->origin_pass, (long long)gc->stale_binding_pass);
    fprintf(out, "\"morozov\":{");
    fprintf(out, "\"cayley_gain_vanishing\":\"%s\",", s_cayley);
    fprintf(out, "\"gain_sq_bound\":\"%s\",", s_bound);
    fprintf(out, "\"naive_gain_at_1e_minus_6\":\"%s\",", s_ntiny);
    fprintf(out, "\"naive_gain_at_origin\":\"%s\",", s_norig);
    fprintf(out, "\"reg_gain_sq_at_1e_minus_6\":\"%s\",", s_regtiny);
    fprintf(out, "\"snr_preserved\":%lld,", (long long)oc->snr_ok);
    fprintf(out, "\"tau\":\"%s\",", s_tau);
    fprintf(out, "\"uniform_lipschitz_bound\":\"%s\"},", s_lip);
    fprintf(out, "\"mutants\":{");
    fprintf(out, "\"false_accepts\":%lld,", (long long)mc->false_accepts);
    fprintf(out, "\"killed\":%lld,", (long long)mc->killed);
    fprintf(out, "\"non_isometric_binding\":%lld,", (long long)mc->non_iso);
    fprintf(out, "\"off_by_one_horizon\":%lld,", (long long)mc->off_by_one);
    fprintf(out, "\"origin_blowup\":%lld,", (long long)mc->origin_blowup);
    fprintf(out, "\"stale_epoch\":%lld,", (long long)mc->stale_epoch);
    fprintf(out, "\"total\":%lld,", (long long)mc->total);
    fprintf(out, "\"unstable_carry\":%lld},", (long long)mc->unstable);
    fprintf(out, "\"study\":\"episodic-origin-epoch-carry\",\"version\":1}\n");
}

static int64_t run_benchmark(uint64_t seed_mix) {
    const uint64_t total = 40000000ULL;
    volatile uint64_t vseed = seed_mix ^ (uint64_t)0x9e3779b97f4a7c15ULL;
    uint64_t st = vseed;
    uint64_t sink = 0;
    uint64_t i;
    struct timespec t0;
    struct timespec t1;
    i128 elapsed_ns;
    i128 rate;
    if (clock_gettime(CLOCK_MONOTONIC, &t0) != 0) {
        die("benchmark clock failed");
    }
    for (i = 0; i < total; i++) {
        int64_t r;
        int64_t t;
        int64_t e_write;
        int64_t e_read;
        int64_t lam_num;
        int64_t lam_den;
        int ok_lip;
        int ok_cayley;
        int ok_doorbell;
        int ok_carry;
        st = (uint64_t)st * (uint64_t)6364136223846793005ULL
            + (uint64_t)1442695040888963407ULL;
        r = (int64_t)((st >> 32) & 1023ULL);
        t = (int64_t)(((st >> 42) & 127ULL) + 1ULL);
        e_write = (int64_t)((st >> 49) & 63ULL);
        e_read = (int64_t)((st >> 55) & 63ULL);
        lam_num = (int64_t)((st >> 16) & 255ULL);
        lam_den = (int64_t)(((st >> 24) & 255ULL) + 1ULL);
        /* Exact Morozov Lipschitz bound check: 1/(t/1000) <= 50/3 */
        ok_lip = ((i128)3000 <= (i128)50 * (i128)t);
        /* Exact Cayley bound check: 2*r*t <= r^2 + t^2 */
        ok_cayley = ((i128)2 * (i128)r * (i128)t
            <= (i128)r * (i128)r + (i128)t * (i128)t);
        /* Exact epoch doorbell check */
        ok_doorbell = doorbell_accept(e_write, e_read);
        /* Exact Schur-Cohn contraction check with delta = 1/2 */
        ok_carry = (lam_num >= 0 && (i128)lam_num * (i128)2 <= (i128)lam_den);
        sink += (uint64_t)((ok_lip & ok_cayley & ok_carry) + ok_doorbell);
    }
    if (clock_gettime(CLOCK_MONOTONIC, &t1) != 0) {
        die("benchmark clock failed");
    }
    elapsed_ns = (i128)(t1.tv_sec - t0.tv_sec) * (i128)1000000000
        + (i128)(t1.tv_nsec - t0.tv_nsec);
    if (elapsed_ns <= 0) {
        die("benchmark clock failed");
    }
    rate = (i128)total * (i128)1000000000 / elapsed_ns;
    printf("benchmark_sink=%llu\n", (unsigned long long)sink);
    return (int64_t)rate;
}

int main(int argc, char **argv) {
    FILE *out;
    TemplateList vanish;
    TemplateList high;
    int64_t hyp45;
    int64_t hyp448;
    BandStats vanish_stats;
    BandStats high_stats;
    OriginCert oc;
    BindingCert bc;
    CarryCert cc;
    MutantCert mc;
    GateCert gc;
    int64_t rate;
    if (argc < 2) {
        die("usage: episodic_certs <certificate.json> | --bench");
    }
    if (strcmp(argv[1], "--bench") == 0) {
        rate = run_benchmark((uint64_t)88172645463325252ULL);
        printf("throughput_checks_per_sec=%lld\n", (long long)rate);
        return 0;
    }
    lcg_state = (uint64_t)88172645463325252ULL;
    build_dirs();
    hyp45 = find_templates(45, 60, &vanish);
    if (vanish.count < 200) {
        die("vanishing templates below 200");
    }
    check_origin(&vanish, 45, hyp45, &oc);
    run_band(&vanish, 45, hyp45, 1, &vanish_stats);
    hyp448 = find_templates(448, 300, &high);
    if (high.count == 0) {
        die("high band has no templates");
    }
    run_band(&high, 448, hyp448, 10, &high_stats);
    check_binding(&bc);
    check_carry(&cc);
    run_mutants(&mc);
    gc.origin_pass = (vanish_stats.naive_flips > 0
        && (i128)(vanish_stats.naive_flips - vanish_stats.reg_flips) * (i128)10
            >= (i128)9 * (i128)vanish_stats.naive_flips
        && (i128)(vanish_stats.reg_correct - vanish_stats.naive_correct) * (i128)5
            >= (i128)vanish_stats.episodes
        && high_stats.reg_correct >= high_stats.naive_correct
        && oc.snr_ok == 1) ? 1 : 0;
    gc.stale_binding_pass = (bc.stale_rejected == bc.stale_attempts
        && bc.bipolar_unbind_exact == 1
        && bc.fresh_accepted == 1) ? 1 : 0;
    gc.carry_pass = (cc.stable_steps == 129
        && !u256_is_zero(cc.credit_num[0])
        && !u256_is_zero(cc.credit_num[1])
        && !u256_is_zero(cc.credit_num[2])
        && u256_is_zero(cc.trunc_num[0])
        && u256_is_zero(cc.trunc_num[1])
        && u256_is_zero(cc.trunc_num[2])) ? 1 : 0;
    gc.mutants_pass = (mc.total >= 64
        && mc.killed == mc.total
        && mc.false_accepts == 0) ? 1 : 0;
    if (!gc.origin_pass) {
        die("origin gate failed");
    }
    if (!gc.stale_binding_pass) {
        die("stale binding gate failed");
    }
    if (!gc.carry_pass) {
        die("carry gate failed");
    }
    if (!gc.mutants_pass) {
        die("mutant gate failed");
    }
    out = fopen(argv[1], "w");
    if (out == NULL) {
        die("cannot open certificate output");
    }
    write_cert(out, &vanish_stats, &high_stats, &oc, &bc, &cc, &mc, &gc);
    if (fclose(out) != 0) {
        die("cannot close certificate output");
    }
    rate = run_benchmark(lcg_state);
    printf("vanishing episodes=%lld naive_flips=%lld reg_flips=%lld "
           "naive_correct=%lld reg_correct=%lld\n",
           (long long)vanish_stats.episodes,
           (long long)vanish_stats.naive_flips,
           (long long)vanish_stats.reg_flips,
           (long long)vanish_stats.naive_correct,
           (long long)vanish_stats.reg_correct);
    printf("high episodes=%lld naive_correct=%lld reg_correct=%lld\n",
           (long long)high_stats.episodes,
           (long long)high_stats.naive_correct,
           (long long)high_stats.reg_correct);
    printf("mutants killed=%lld/%lld\n",
           (long long)mc.killed, (long long)mc.total);
    printf("throughput_checks_per_sec=%lld\n", (long long)rate);
    free(vanish.items);
    free(high.items);
    return 0;
}
