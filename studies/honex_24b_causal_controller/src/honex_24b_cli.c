#define _POSIX_C_SOURCE 200809L

#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "honex_24b.h"

/* ---------- Exact Portable Hashing & PRNG (Zero Float) ---------- */

static uint64_t fnv1a_init(void) {
    return UINT64_C(0xcbf29ce484222325);
}

static uint64_t fnv1a_u64(uint64_t h, uint64_t v) {
    for (unsigned int i = 0U; i < 8U; ++i) {
        h ^= (v >> (8U * i)) & UINT64_C(0xFF);
        h *= UINT64_C(0x100000001b3);
    }
    return h;
}

static uint64_t splitmix64_next(uint64_t *state) {
    *state += UINT64_C(0x9E3779B97F4A7C15);
    uint64_t z = *state;
    z = (z ^ (z >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94D049BB133111EB);
    return z ^ (z >> 31);
}

static int64_t decode_i64_le(const uint8_t buf[8]) {
    uint64_t u = ((uint64_t)buf[0]) |
                 ((uint64_t)buf[1] << 8) |
                 ((uint64_t)buf[2] << 16) |
                 ((uint64_t)buf[3] << 24) |
                 ((uint64_t)buf[4] << 32) |
                 ((uint64_t)buf[5] << 40) |
                 ((uint64_t)buf[6] << 48) |
                 ((uint64_t)buf[7] << 56);
    int64_t s;
    memcpy(&s, &u, sizeof(s));
    return s;
}

/* ---------- Parity Suite ---------- */

typedef struct {
    const char *name;
    uint32_t p_star_q16;
    int64_t tau0_q32;
    uint64_t n_steps;
    uint64_t esc_count;
    uint64_t hard_cap_hits;
    int64_t final_tau_q32;
    int64_t final_debt_q32;
    int64_t final_drift_q32;
    int64_t min_debt_q32;
    int64_t max_debt_q32;
    uint64_t trace_fnv64;
} ParityCaseResult;

static int check_in_box(const HoneX24State *st, const HoneX24Config *cfg) {
    if (st->tau_q32 < 0 || st->tau_q32 > HONEX24_M_MAX_Q32) {
        return 0;
    }
    if (st->debt_q32 < -cfg->d_max_q32 || st->debt_q32 > cfg->d_max_q32) {
        return 0;
    }
    if (st->drift_q32 < -HONEX24_DRIFT_MAX_Q32 || st->drift_q32 > HONEX24_DRIFT_MAX_Q32) {
        return 0;
    }
    return 1;
}

static int run_parity_case_cfg(
    const char *name,
    const HoneX24Config *cfg,
    int64_t tau0_q32,
    const int64_t *margins,
    uint64_t n_steps,
    ParityCaseResult *out
) {
    if (!honex24_validate_config(cfg)) {
        return 0;
    }
    HoneX24State st;
    honex24_init(&st, tau0_q32);
    if (!check_in_box(&st, cfg)) {
        return 0;
    }

    uint64_t esc_count = 0;
    uint64_t hard_cap_hits = 0;
    int64_t min_debt = st.debt_q32;
    int64_t max_debt = st.debt_q32;
    uint64_t h = fnv1a_init();

    for (uint64_t t = 0; t < n_steps; ++t) {
        if (st.debt_q32 >= cfg->d_hard_q32) {
            hard_cap_hits += 1;
        }
        int esc = honex24_step(&st, cfg, margins[t]);
        if (!check_in_box(&st, cfg)) {
            return 0;
        }
        if (esc != 0 && esc != 1) {
            return 0;
        }
        esc_count += (uint64_t)esc;
        if (st.debt_q32 < min_debt) {
            min_debt = st.debt_q32;
        }
        if (st.debt_q32 > max_debt) {
            max_debt = st.debt_q32;
        }
        h = fnv1a_u64(h, t);
        h = fnv1a_u64(h, (uint64_t)esc);
        h = fnv1a_u64(h, (uint64_t)st.tau_q32);
        h = fnv1a_u64(h, (uint64_t)st.debt_q32);
        h = fnv1a_u64(h, (uint64_t)st.drift_q32);
    }

    out->name = name;
    out->p_star_q16 = cfg->p_star_q16;
    out->tau0_q32 = tau0_q32;
    out->n_steps = n_steps;
    out->esc_count = esc_count;
    out->hard_cap_hits = hard_cap_hits;
    out->final_tau_q32 = st.tau_q32;
    out->final_debt_q32 = st.debt_q32;
    out->final_drift_q32 = st.drift_q32;
    out->min_debt_q32 = min_debt;
    out->max_debt_q32 = max_debt;
    out->trace_fnv64 = h;
    return 1;
}

static int run_parity_case(
    const char *name,
    uint32_t p_star_q16,
    int64_t tau0_q32,
    const int64_t *margins,
    uint64_t n_steps,
    ParityCaseResult *out
) {
    HoneX24Config cfg = honex24_default_config(p_star_q16);
    return run_parity_case_cfg(name, &cfg, tau0_q32, margins, n_steps, out);
}

static void fill_multiphase_stream(int64_t *buf, uint64_t n_steps, uint64_t seed) {
    uint64_t rng = seed;
    for (uint64_t t = 0; t < n_steps; ++t) {
        uint64_t r = splitmix64_next(&rng);
        uint64_t phase = t / 2000U;
        int64_t m = 0;
        if (phase == 0U) {
            /* Moderate-scale positive margins in [0, 16) */
            m = (int64_t)(r & ((UINT64_C(1) << 36) - UINT64_C(1)));
        } else if (phase == 1U) {
            /* Abrupt downward collapse to [0, 2) */
            m = (int64_t)(r & ((UINT64_C(1) << 33) - UINT64_C(1)));
        } else if (phase == 2U) {
            /* Abrupt upward jump to [8, 40) with occasional low spikes */
            if ((r & UINT64_C(0x1F)) == UINT64_C(0)) {
                m = (int64_t)((r >> 8) & ((UINT64_C(1) << 31) - UINT64_C(1)));
            } else {
                m = (INT64_C(8) << 32) +
                    (int64_t)((r >> 8) & ((UINT64_C(1) << 37) - UINT64_C(1)));
            }
        } else if (phase == 3U) {
            /* Alternating adversarial bursts of 0 and 128 every 128 tokens */
            if (((t >> 7) & UINT64_C(1)) == UINT64_C(0)) {
                m = (int64_t)(r & ((UINT64_C(1) << 30) - UINT64_C(1)));
            } else {
                m = (INT64_C(128) << 32) +
                    (int64_t)(r & ((UINT64_C(1) << 35) - UINT64_C(1)));
            }
        } else {
            /* Out-of-range signed extremes mixed with normal margins */
            uint64_t tag = r & UINT64_C(0x3F);
            if (tag == UINT64_C(0)) {
                m = INT64_MIN;
            } else if (tag == UINT64_C(1)) {
                m = INT64_MAX;
            } else {
                m = (int64_t)((r >> 6) & ((UINT64_C(1) << 35) - UINT64_C(1)));
            }
        }
        buf[t] = m;
    }
}

static int cmd_parity(const char *out_path) {
    static const int64_t fshr_xs[] = {
        INT64_MIN,
        INT64_MIN + INT64_C(1),
        -HONEX24_M_MAX_Q32,
        -HONEX24_SCALE32 - INT64_C(1),
        -HONEX24_SCALE32,
        INT64_C(-65537),
        INT64_C(-65536),
        INT64_C(-3),
        INT64_C(-2),
        INT64_C(-1),
        INT64_C(0),
        INT64_C(1),
        INT64_C(65535),
        INT64_C(65536),
        HONEX24_SCALE32,
        HONEX24_M_MAX_Q32,
        INT64_MAX - INT64_C(1),
        INT64_MAX
    };
    static const uint32_t fshr_ks[] = {0U, 1U, 2U, 4U, 9U, 16U, 20U, 32U, 62U};

    uint64_t fshr_hash = fnv1a_init();
    size_t n_xs = sizeof(fshr_xs) / sizeof(fshr_xs[0]);
    size_t n_ks = sizeof(fshr_ks) / sizeof(fshr_ks[0]);
    for (size_t i = 0; i < n_xs; ++i) {
        for (size_t j = 0; j < n_ks; ++j) {
            int64_t q = honex24_fshr64(fshr_xs[i], fshr_ks[j]);
            fshr_hash = fnv1a_u64(fshr_hash, (uint64_t)fshr_xs[i]);
            fshr_hash = fnv1a_u64(fshr_hash, (uint64_t)fshr_ks[j]);
            fshr_hash = fnv1a_u64(fshr_hash, (uint64_t)q);
        }
    }

    const int64_t tau_dev10 = (INT64_C(3) << 32) + (INT64_C(1) << 29); /* 3.125 */
    const int64_t tau_dev05 = (INT64_C(1) << 32) + (INT64_C(1) << 31); /* 1.500 */

    /* Case 1: extreme_int64_boundaries (1000 steps) */
    static const int64_t boundary_pat[10] = {
        INT64_MIN,
        INT64_MIN + INT64_C(1),
        INT64_C(-1),
        INT64_C(0),
        INT64_C(1),
        HONEX24_M_MAX_Q32 - INT64_C(1),
        HONEX24_M_MAX_Q32,
        HONEX24_M_MAX_Q32 + INT64_C(1),
        INT64_MAX - INT64_C(1),
        INT64_MAX
    };
    int64_t *buf_bound = (int64_t *)malloc(1000U * sizeof(int64_t));
    int64_t *buf_zero = (int64_t *)malloc(2000U * sizeof(int64_t));
    int64_t *buf_max = (int64_t *)malloc(2000U * sizeof(int64_t));
    int64_t *buf_multi10 = (int64_t *)malloc(10000U * sizeof(int64_t));
    int64_t *buf_multi05 = (int64_t *)malloc(10000U * sizeof(int64_t));
    if (!buf_bound || !buf_zero || !buf_max || !buf_multi10 || !buf_multi05) {
        fprintf(stderr, "ERROR: allocation failed in parity harness\n");
        free(buf_bound);
        free(buf_zero);
        free(buf_max);
        free(buf_multi10);
        free(buf_multi05);
        return 1;
    }

    for (size_t i = 0; i < 1000U; ++i) {
        buf_bound[i] = boundary_pat[i % 10U];
    }
    for (size_t i = 0; i < 2000U; ++i) {
        buf_zero[i] = INT64_C(0);
        buf_max[i] = HONEX24_M_MAX_Q32;
    }
    fill_multiphase_stream(buf_multi10, 10000U, UINT64_C(0x2026121400000001));
    fill_multiphase_stream(buf_multi05, 10000U, UINT64_C(0x2026121400000002));

    int64_t buf_upper_clamp[64];
    static const int64_t upper_clamp_pat[4] = {
        INT64_MAX, HONEX24_M_MAX_Q32 + INT64_C(1), HONEX24_M_MAX_Q32, INT64_MIN
    };
    for (size_t i = 0; i < 64U; ++i) {
        buf_upper_clamp[i] = upper_clamp_pat[i % 4U];
    }
    int64_t buf_eta_floor[64];
    for (size_t i = 0; i < 64U; ++i) {
        buf_eta_floor[i] = ((i & 1U) == 0U) ? INT64_C(0) : HONEX24_SCALE32;
    }
    HoneX24Config cfg_eta_floor = honex24_default_config(HONEX24_P10_Q16);
    cfg_eta_floor.eta_slow = 16U;
    cfg_eta_floor.eta_med = 16U;
    cfg_eta_floor.eta_fast_down = 16U;
    cfg_eta_floor.eta_fast_up = 16U;

    ParityCaseResult cases[8];
    int ok = 1;
    ok &= run_parity_case("extreme_int64_boundaries_p10", HONEX24_P10_Q16, tau_dev10, buf_bound, 1000U, &cases[0]);
    ok &= run_parity_case("adversarial_all_zero_p10", HONEX24_P10_Q16, tau_dev10, buf_zero, 2000U, &cases[1]);
    ok &= run_parity_case("adversarial_all_max_p10", HONEX24_P10_Q16, tau_dev10, buf_max, 2000U, &cases[2]);
    ok &= run_parity_case("adversarial_all_zero_p05", HONEX24_P05_Q16, tau_dev05, buf_zero, 2000U, &cases[3]);
    ok &= run_parity_case("multiphase_splitmix64_p10", HONEX24_P10_Q16, tau_dev10, buf_multi10, 10000U, &cases[4]);
    ok &= run_parity_case("multiphase_splitmix64_p05", HONEX24_P05_Q16, tau_dev05, buf_multi05, 10000U, &cases[5]);
    ok &= run_parity_case("upper_margin_clamp_at_mmax_p10", HONEX24_P10_Q16, HONEX24_M_MAX_Q32, buf_upper_clamp, 64U, &cases[6]);
    ok &= run_parity_case_cfg("eta_floor_shift16_p10", &cfg_eta_floor, INT64_C(0), buf_eta_floor, 64U, &cases[7]);

    free(buf_bound);
    free(buf_zero);
    free(buf_max);
    free(buf_multi10);
    free(buf_multi05);

    if (!ok) {
        fprintf(stderr, "ERROR: parity invariant check failed\n");
        return 1;
    }

    FILE *fp = stdout;
    if (out_path != NULL) {
        fp = fopen(out_path, "wb");
        if (fp == NULL) {
            fprintf(stderr, "ERROR: could not open output file %s: %s\n", out_path, strerror(errno));
            return 1;
        }
    }

    fprintf(fp, "{\n");
    fprintf(fp, "  \"abi\": {\n");
    fprintf(fp, "    \"offset_debt_q32\": %zu,\n", offsetof(HoneX24State, debt_q32));
    fprintf(fp, "    \"offset_drift_q32\": %zu,\n", offsetof(HoneX24State, drift_q32));
    fprintf(fp, "    \"offset_tau_q32\": %zu,\n", offsetof(HoneX24State, tau_q32));
    fprintf(fp, "    \"sizeof_state_bytes\": %zu\n", sizeof(HoneX24State));
    fprintf(fp, "  },\n");
    fprintf(fp, "  \"cases\": [\n");
    for (size_t i = 0; i < 8U; ++i) {
        const ParityCaseResult *c = &cases[i];
        fprintf(fp, "    {\n");
        fprintf(fp, "      \"esc_count\": %" PRIu64 ",\n", c->esc_count);
        fprintf(fp, "      \"final_debt_q32\": %" PRId64 ",\n", c->final_debt_q32);
        fprintf(fp, "      \"final_drift_q32\": %" PRId64 ",\n", c->final_drift_q32);
        fprintf(fp, "      \"final_tau_q32\": %" PRId64 ",\n", c->final_tau_q32);
        fprintf(fp, "      \"hard_cap_hits\": %" PRIu64 ",\n", c->hard_cap_hits);
        fprintf(fp, "      \"max_debt_q32\": %" PRId64 ",\n", c->max_debt_q32);
        fprintf(fp, "      \"min_debt_q32\": %" PRId64 ",\n", c->min_debt_q32);
        fprintf(fp, "      \"n_steps\": %" PRIu64 ",\n", c->n_steps);
        fprintf(fp, "      \"name\": \"%s\",\n", c->name);
        fprintf(fp, "      \"p_star_q16\": %" PRIu32 ",\n", c->p_star_q16);
        fprintf(fp, "      \"tau0_q32\": %" PRId64 ",\n", c->tau0_q32);
        fprintf(fp, "      \"trace_fnv64\": \"%016" PRIx64 "\"\n", c->trace_fnv64);
        fprintf(fp, "    }%s\n", (i + 1U < 8U) ? "," : "");
    }
    fprintf(fp, "  ],\n");
    fprintf(fp, "  \"fshr64_grid_count\": %zu,\n", n_xs * n_ks);
    fprintf(fp, "  \"fshr64_grid_fnv64\": \"%016" PRIx64 "\",\n", fshr_hash);
    fprintf(fp, "  \"schema_version\": \"honex24-parity-v1\"\n");
    fprintf(fp, "}\n");

    if (out_path != NULL) {
        if (fclose(fp) != 0) {
            fprintf(stderr, "ERROR: fclose failed for %s\n", out_path);
            return 1;
        }
    }
    return 0;
}

/* ---------- Stream Replay (C11 <-> Python Benchmark Cross-Check) ---------- */

static int cmd_stream(const char *p_arg, const char *tau0_arg, const char *in_path) {
    char *endptr = NULL;
    unsigned long p_ul = strtoul(p_arg, &endptr, 10);
    if (endptr == p_arg || *endptr != '\0' || p_ul < 1UL || p_ul > 65535UL) {
        fprintf(stderr, "ERROR: invalid p_star_q16: %s\n", p_arg);
        return 1;
    }
    long long tau0_ll = strtoll(tau0_arg, &endptr, 10);
    if (endptr == tau0_arg || *endptr != '\0') {
        fprintf(stderr, "ERROR: invalid tau0_q32: %s\n", tau0_arg);
        return 1;
    }

    FILE *fp = fopen(in_path, "rb");
    if (fp == NULL) {
        fprintf(stderr, "ERROR: cannot open %s: %s\n", in_path, strerror(errno));
        return 1;
    }

    HoneX24Config cfg = honex24_default_config((uint32_t)p_ul);
    if (!honex24_validate_config(&cfg)) {
        fclose(fp);
        fprintf(stderr, "ERROR: invalid config\n");
        return 1;
    }
    HoneX24State st;
    honex24_init(&st, (int64_t)tau0_ll);

    uint8_t raw[8];
    uint64_t n_steps = 0;
    uint64_t esc_count = 0;
    uint64_t trace_h = fnv1a_init();
    uint64_t esc_h = fnv1a_init();

    for (;;) {
        size_t got = fread(raw, 1U, 8U, fp);
        if (got == 0U) {
            break;
        }
        if (got != 8U) {
            fclose(fp);
            fprintf(stderr, "ERROR: truncated int64 stream in %s\n", in_path);
            return 1;
        }
        int64_t m = decode_i64_le(raw);
        int esc = honex24_step(&st, &cfg, m);
        if (!check_in_box(&st, &cfg)) {
            fclose(fp);
            fprintf(stderr, "ERROR: state escaped invariant box at step %" PRIu64 "\n", n_steps);
            return 1;
        }
        esc_count += (uint64_t)esc;
        esc_h = fnv1a_u64(esc_h, (uint64_t)esc);
        trace_h = fnv1a_u64(trace_h, n_steps);
        trace_h = fnv1a_u64(trace_h, (uint64_t)esc);
        trace_h = fnv1a_u64(trace_h, (uint64_t)st.tau_q32);
        trace_h = fnv1a_u64(trace_h, (uint64_t)st.debt_q32);
        trace_h = fnv1a_u64(trace_h, (uint64_t)st.drift_q32);
        n_steps += 1U;
    }

    if (fclose(fp) != 0) {
        fprintf(stderr, "ERROR: fclose failed for %s\n", in_path);
        return 1;
    }

    printf("{\n");
    printf("  \"esc_count\": %" PRIu64 ",\n", esc_count);
    printf("  \"esc_fnv64\": \"%016" PRIx64 "\",\n", esc_h);
    printf("  \"final_debt_q32\": %" PRId64 ",\n", st.debt_q32);
    printf("  \"final_drift_q32\": %" PRId64 ",\n", st.drift_q32);
    printf("  \"final_tau_q32\": %" PRId64 ",\n", st.tau_q32);
    printf("  \"n_steps\": %" PRIu64 ",\n", n_steps);
    printf("  \"trace_fnv64\": \"%016" PRIx64 "\"\n", trace_h);
    printf("}\n");
    return 0;
}

/* ---------- C11 -O2 Step Latency Microbenchmark ---------- */

static double now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

/* Steelmanned O(W) maintained-sorted-array sliding window controller. */
typedef struct {
    float *ring;
    float *sorted;
    size_t cap;
    size_t len;
    size_t pos;
    float target_rate;
    float kp;
    float hard_cap;
    uint64_t n_seen;
    uint64_t n_esc;
} SlidingSortedCtrl;

static int sliding_sorted_init(SlidingSortedCtrl *c, size_t cap, float target_rate) {
    c->ring = (float *)calloc(cap, sizeof(float));
    c->sorted = (float *)calloc(cap, sizeof(float));
    if (!c->ring || !c->sorted) {
        free(c->ring);
        free(c->sorted);
        return 0;
    }
    c->cap = cap;
    c->len = 0;
    c->pos = 0;
    c->target_rate = target_rate;
    c->kp = 1.5f;
    c->hard_cap = target_rate;
    c->n_seen = 0;
    c->n_esc = 0;
    return 1;
}

static void sliding_sorted_free(SlidingSortedCtrl *c) {
    free(c->ring);
    free(c->sorted);
}

static size_t lower_bound_f32(const float *arr, size_t n, float x) {
    size_t lo = 0, hi = n;
    while (lo < hi) {
        size_t mid = lo + ((hi - lo) >> 1);
        if (arr[mid] < x) {
            lo = mid + 1U;
        } else {
            hi = mid;
        }
    }
    return lo;
}

static inline int sliding_sorted_step(SlidingSortedCtrl *c, float margin) {
    int esc = 0;
    if (c->len >= 32U) {
        float obs = (c->n_seen > 0U) ? ((float)c->n_esc / (float)c->n_seen) : c->target_rate;
        float q = c->target_rate - c->kp * (obs - c->target_rate);
        if (q < 0.005f) q = 0.005f;
        if (q > 0.25f) q = 0.25f;
        size_t idx = (size_t)(q * (float)(c->len - 1U));
        float tau = c->sorted[idx];
        if (obs <= c->hard_cap && margin <= tau) {
            esc = 1;
        }
    } else if (margin <= 3.125f) {
        esc = 1;
    }

    if (c->len == c->cap) {
        float old_v = c->ring[c->pos];
        size_t old_idx = lower_bound_f32(c->sorted, c->len, old_v);
        if (old_idx < c->len - 1U) {
            memmove(&c->sorted[old_idx], &c->sorted[old_idx + 1U], (c->len - 1U - old_idx) * sizeof(float));
        }
        c->len -= 1U;
    }
    c->ring[c->pos] = margin;
    c->pos = (c->pos + 1U) % c->cap;

    size_t ins = lower_bound_f32(c->sorted, c->len, margin);
    if (ins < c->len) {
        memmove(&c->sorted[ins + 1U], &c->sorted[ins], (c->len - ins) * sizeof(float));
    }
    c->sorted[ins] = margin;
    c->len += 1U;

    c->n_seen += 1U;
    c->n_esc += (uint64_t)esc;
    return esc;
}

/* Exact np.quantile equivalent: copy ring buffer + Hoare quickselect (O(W) average). */
static float quickselect_f32(float *arr, size_t n, size_t k) {
    size_t lo = 0, hi = n - 1U;
    while (lo < hi) {
        size_t mid = lo + ((hi - lo) >> 1);
        float pivot = arr[mid];
        size_t i = lo, j = hi;
        while (i <= j) {
            while (arr[i] < pivot) ++i;
            while (arr[j] > pivot) --j;
            if (i <= j) {
                float tmp = arr[i];
                arr[i] = arr[j];
                arr[j] = tmp;
                ++i;
                if (j == 0U) break;
                --j;
            }
        }
        if (k <= j) {
            hi = j;
        } else if (k >= i) {
            lo = i;
        } else {
            break;
        }
    }
    return arr[k];
}

typedef struct {
    float *ring;
    float *scratch;
    size_t cap;
    size_t len;
    size_t pos;
    float target_rate;
    float kp;
    float hard_cap;
    uint64_t n_seen;
    uint64_t n_esc;
} SlidingQSelCtrl;

static int sliding_qsel_init(SlidingQSelCtrl *c, size_t cap, float target_rate) {
    c->ring = (float *)calloc(cap, sizeof(float));
    c->scratch = (float *)calloc(cap, sizeof(float));
    if (!c->ring || !c->scratch) {
        free(c->ring);
        free(c->scratch);
        return 0;
    }
    c->cap = cap;
    c->len = 0;
    c->pos = 0;
    c->target_rate = target_rate;
    c->kp = 1.5f;
    c->hard_cap = target_rate;
    c->n_seen = 0;
    c->n_esc = 0;
    return 1;
}

static void sliding_qsel_free(SlidingQSelCtrl *c) {
    free(c->ring);
    free(c->scratch);
}

static inline int sliding_qsel_step(SlidingQSelCtrl *c, float margin) {
    int esc = 0;
    if (c->len >= 32U) {
        float obs = (c->n_seen > 0U) ? ((float)c->n_esc / (float)c->n_seen) : c->target_rate;
        float q = c->target_rate - c->kp * (obs - c->target_rate);
        if (q < 0.005f) q = 0.005f;
        if (q > 0.25f) q = 0.25f;
        memcpy(c->scratch, c->ring, c->len * sizeof(float));
        size_t idx = (size_t)(q * (float)(c->len - 1U));
        float tau = quickselect_f32(c->scratch, c->len, idx);
        if (obs <= c->hard_cap && margin <= tau) {
            esc = 1;
        }
    } else if (margin <= 3.125f) {
        esc = 1;
    }
    c->ring[c->pos] = margin;
    c->pos = (c->pos + 1U) % c->cap;
    if (c->len < c->cap) {
        c->len += 1U;
    }
    c->n_seen += 1U;
    c->n_esc += (uint64_t)esc;
    return esc;
}

static int cmd_bench(uint64_t n_steps) {
    const uint64_t max_bench_steps = UINT64_C(100000000);
    if (n_steps == 0U || n_steps > max_bench_steps ||
        n_steps > (uint64_t)(SIZE_MAX / sizeof(int64_t))) {
        fprintf(stderr, "ERROR: n_steps out of supported range [1, %" PRIu64 "]\n", max_bench_steps);
        return 2;
    }
    const size_t n_alloc = (size_t)n_steps;
    int64_t *margins_q32 = (int64_t *)malloc(n_alloc * sizeof(int64_t));
    float *margins_f32 = (float *)malloc(n_alloc * sizeof(float));
    if (!margins_q32 || !margins_f32) {
        fprintf(stderr, "ERROR: allocation failed in bench\n");
        free(margins_q32);
        free(margins_f32);
        return 1;
    }

    uint64_t rng = UINT64_C(0xBEEF20261214CAFE);
    for (uint64_t t = 0; t < n_steps; ++t) {
        uint64_t r = splitmix64_next(&rng);
        /* Deterministic mixture in [0, 32) Q32.32 */
        int64_t m = (int64_t)(r & ((UINT64_C(1) << 37) - UINT64_C(1)));
        margins_q32[t] = m;
        margins_f32[t] = (float)((double)m / 4294967296.0);
    }

    const int n_trials = 5;
    double t_honex[5], t_w256_sorted[5], t_w2048_sorted[5], t_w2048_qsel[5], t_static[5];
    uint64_t sink_honex = 0, sink_w256 = 0, sink_w2048_s = 0, sink_w2048_q = 0, sink_static = 0;

    /* 1. HoneX24 (24 B) */
    HoneX24Config cfg = honex24_default_config(HONEX24_P10_Q16);
    const int64_t tau0 = (INT64_C(3) << 32) + (INT64_C(1) << 29);
    for (int tr = -1; tr < n_trials; ++tr) {
        HoneX24State st;
        honex24_init(&st, tau0);
        uint64_t esc_sum = 0;
        double s0 = now_ns();
        for (uint64_t t = 0; t < n_steps; ++t) {
            esc_sum += (uint64_t)honex24_step(&st, &cfg, margins_q32[t]);
        }
        double dt = (now_ns() - s0) / (double)n_steps;
        if (tr >= 0) {
            t_honex[tr] = dt;
            sink_honex = esc_sum ^ (uint64_t)st.tau_q32;
        }
    }

    /* 2. Static tau (8 B comparison baseline) */
    for (int tr = -1; tr < n_trials; ++tr) {
        uint64_t esc_sum = 0;
        double s0 = now_ns();
        for (uint64_t t = 0; t < n_steps; ++t) {
            esc_sum += (margins_q32[t] <= tau0) ? 1U : 0U;
        }
        double dt = (now_ns() - s0) / (double)n_steps;
        if (tr >= 0) {
            t_static[tr] = dt;
            sink_static = esc_sum;
        }
    }

    /* 3. W=256 maintained sorted array (1,024 B ring + 1,024 B sorted) */
    for (int tr = -1; tr < n_trials; ++tr) {
        SlidingSortedCtrl c;
        if (!sliding_sorted_init(&c, 256U, 0.10f)) {
            free(margins_q32);
            free(margins_f32);
            return 1;
        }
        uint64_t esc_sum = 0;
        double s0 = now_ns();
        for (uint64_t t = 0; t < n_steps; ++t) {
            esc_sum += (uint64_t)sliding_sorted_step(&c, margins_f32[t]);
        }
        double dt = (now_ns() - s0) / (double)n_steps;
        sliding_sorted_free(&c);
        if (tr >= 0) {
            t_w256_sorted[tr] = dt;
            sink_w256 = esc_sum;
        }
    }

    /* 4. W=2048 maintained sorted array (8,192 B ring + 8,192 B sorted) */
    for (int tr = -1; tr < n_trials; ++tr) {
        SlidingSortedCtrl c;
        if (!sliding_sorted_init(&c, 2048U, 0.10f)) {
            free(margins_q32);
            free(margins_f32);
            return 1;
        }
        uint64_t esc_sum = 0;
        double s0 = now_ns();
        for (uint64_t t = 0; t < n_steps; ++t) {
            esc_sum += (uint64_t)sliding_sorted_step(&c, margins_f32[t]);
        }
        double dt = (now_ns() - s0) / (double)n_steps;
        sliding_sorted_free(&c);
        if (tr >= 0) {
            t_w2048_sorted[tr] = dt;
            sink_w2048_s = esc_sum;
        }
    }

    /* 5. W=2048 copy + quickselect (exact np.quantile model; 100k steps scaled to ns/tok to keep runtime fast) */
    const uint64_t qsel_steps = (n_steps > 100000U) ? 100000U : n_steps;
    for (int tr = -1; tr < n_trials; ++tr) {
        SlidingQSelCtrl c;
        if (!sliding_qsel_init(&c, 2048U, 0.10f)) {
            free(margins_q32);
            free(margins_f32);
            return 1;
        }
        uint64_t esc_sum = 0;
        double s0 = now_ns();
        for (uint64_t t = 0; t < qsel_steps; ++t) {
            esc_sum += (uint64_t)sliding_qsel_step(&c, margins_f32[t]);
        }
        double dt = (now_ns() - s0) / (double)qsel_steps;
        sliding_qsel_free(&c);
        if (tr >= 0) {
            t_w2048_qsel[tr] = dt;
            sink_w2048_q = esc_sum;
        }
    }

    qsort(t_honex, (size_t)n_trials, sizeof(double), cmp_double);
    qsort(t_static, (size_t)n_trials, sizeof(double), cmp_double);
    qsort(t_w256_sorted, (size_t)n_trials, sizeof(double), cmp_double);
    qsort(t_w2048_sorted, (size_t)n_trials, sizeof(double), cmp_double);
    qsort(t_w2048_qsel, (size_t)n_trials, sizeof(double), cmp_double);

    double med_honex = t_honex[n_trials / 2];
    double med_static = t_static[n_trials / 2];
    double med_w256 = t_w256_sorted[n_trials / 2];
    double med_w2048_s = t_w2048_sorted[n_trials / 2];
    double med_w2048_q = t_w2048_qsel[n_trials / 2];

    printf("{\n");
    printf("  \"n_steps\": %" PRIu64 ",\n", n_steps);
    printf("  \"qsel_steps\": %" PRIu64 ",\n", qsel_steps);
    printf("  \"trials\": %d,\n", n_trials);
    printf("  \"controllers\": {\n");
    printf("    \"honex24\": {\n");
    printf("      \"state_bytes\": %zu,\n", sizeof(HoneX24State));
    printf("      \"median_ns_per_token\": %.3f,\n", med_honex);
    printf("      \"mtok_per_sec\": %.3f,\n", 1000.0 / med_honex);
    printf("      \"sink\": \"%" PRIu64 "\"\n", sink_honex);
    printf("    },\n");
    printf("    \"static_tau\": {\n");
    printf("      \"state_bytes\": 8,\n");
    printf("      \"median_ns_per_token\": %.3f,\n", med_static);
    printf("      \"mtok_per_sec\": %.3f,\n", 1000.0 / med_static);
    printf("      \"sink\": \"%" PRIu64 "\"\n", sink_static);
    printf("    },\n");
    printf("    \"sliding_w256_sorted\": {\n");
    printf("      \"ring_bytes\": 1024,\n");
    printf("      \"total_bytes\": 2048,\n");
    printf("      \"median_ns_per_token\": %.3f,\n", med_w256);
    printf("      \"mtok_per_sec\": %.3f,\n", 1000.0 / med_w256);
    printf("      \"speedup_honex24\": %.2f,\n", med_w256 / med_honex);
    printf("      \"sink\": \"%" PRIu64 "\"\n", sink_w256);
    printf("    },\n");
    printf("    \"sliding_w2048_sorted\": {\n");
    printf("      \"ring_bytes\": 8192,\n");
    printf("      \"total_bytes\": 16384,\n");
    printf("      \"median_ns_per_token\": %.3f,\n", med_w2048_s);
    printf("      \"mtok_per_sec\": %.3f,\n", 1000.0 / med_w2048_s);
    printf("      \"speedup_honex24\": %.2f,\n", med_w2048_s / med_honex);
    printf("      \"sink\": \"%" PRIu64 "\"\n", sink_w2048_s);
    printf("    },\n");
    printf("    \"sliding_w2048_quickselect\": {\n");
    printf("      \"ring_bytes\": 8192,\n");
    printf("      \"total_bytes\": 16384,\n");
    printf("      \"median_ns_per_token\": %.3f,\n", med_w2048_q);
    printf("      \"mtok_per_sec\": %.3f,\n", 1000.0 / med_w2048_q);
    printf("      \"speedup_honex24\": %.2f,\n", med_w2048_q / med_honex);
    printf("      \"sink\": \"%" PRIu64 "\"\n", sink_w2048_q);
    printf("    }\n");
    printf("  }\n");
    printf("}\n");

    free(margins_q32);
    free(margins_f32);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s --parity [out.json] | --stream <p_q16> <tau0_q32> <in.bin> | --bench [n_steps]\n", argv[0]);
        return 2;
    }
    if (strcmp(argv[1], "--parity") == 0) {
        const char *out_path = (argc >= 3) ? argv[2] : NULL;
        return cmd_parity(out_path);
    }
    if (strcmp(argv[1], "--stream") == 0) {
        if (argc != 5) {
            fprintf(stderr, "Usage: %s --stream <p_q16> <tau0_q32> <in.bin>\n", argv[0]);
            return 2;
        }
        return cmd_stream(argv[2], argv[3], argv[4]);
    }
    if (strcmp(argv[1], "--bench") == 0) {
        uint64_t n_steps = UINT64_C(1000000);
        if (argc >= 3) {
            char *endptr = NULL;
            errno = 0;
            unsigned long long parsed = strtoull(argv[2], &endptr, 10);
            if (argv[2][0] == '-' || errno == ERANGE || endptr == argv[2] ||
                *endptr != '\0' || parsed == 0ULL || parsed > 100000000ULL) {
                fprintf(stderr, "ERROR: invalid n_steps (expected 1..100000000): %s\n", argv[2]);
                return 2;
            }
            n_steps = (uint64_t)parsed;
        }
        return cmd_bench(n_steps);
    }
    fprintf(stderr, "ERROR: unknown subcommand %s\n", argv[1]);
    return 2;
}
