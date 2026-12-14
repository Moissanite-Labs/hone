/*
 * sixhundred_cell_c11.c
 * Standalone C11 AVX-512 VBMI + VNNI Kernel for Hone-0 v2 600-Cell+8 (1 B / 4D = 2.0000 bpw, 1 KiB L1 LUT)
 *
 * Compile:
 *   gcc -std=c11 -O3 -march=native -ffp-contract=off -Wall -Wextra -Werror -pthread \
 *       -shared -fPIC sixhundred_cell_c11.c -o libsixhundred_cell_c11.so -lm
 */

#define _POSIX_C_SOURCE 200809L

#include "sixhundred_cell_c11.h"

#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VBMI__) && defined(__AVX512VNNI__) && defined(__AVX512VL__)
#include <immintrin.h>
#define SHC_HAS_AVX512_VBMI_VNNI 1
#else
#define SHC_HAS_AVX512_VBMI_VNNI 0
#endif

static pthread_once_t g_shc_init_once   = PTHREAD_ONCE_INIT;
static int            g_shc_init_status = -1;
static float          g_dirs_f64_as_f32[128][4];
static float          g_cb_f32[256][4];
static int8_t         g_lut_i8[256][4];              /* 1,024 B (1.000 KiB) canonical signed int8 LUT */
_Alignas(64) static uint8_t g_lut_u8_p[4][256]; /* 1,024 B (1.000 KiB = 16 ZMM registers) plane-major biased uint8 LUT */

static const double G_CHI4_GAINS[2] = {1.356056, 2.430043};
static const double G_Q_SCALE       = 52.0; /* 52 * 2.430043 = 126.36 <= 127 */

int shc_has_avx512_vbmi_vnni(void) {
    return SHC_HAS_AVX512_VBMI_VNNI;
}

const int8_t *shc_get_lut_i8(void) {
    if (shc_init() != 0) return NULL;
    return &g_lut_i8[0][0];
}

const float *shc_get_codebook_f32(void) {
    if (shc_init() != 0) return NULL;
    return &g_cb_f32[0][0];
}

static inline uint64_t shc_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

/* Portable IEEE-754 binary16 <-> binary32 */
static float shc_fp16_to_fp32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp -= 1;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float out = 0.0f;
    memcpy(&out, &bits, sizeof(float));
    return out;
}

static uint16_t shc_fp32_to_fp16(float f) {
    uint32_t bits = 0;
    memcpy(&bits, &f, sizeof(uint32_t));
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        uint32_t shift    = (uint32_t)(14 - exp);
        uint32_t half_bit = 1u << (shift - 1u);
        uint32_t odd_bit  = (mant >> shift) & 1u;
        uint32_t rem_mask = half_bit - 1u;
        uint32_t rounded  = (mant >> shift) + (((mant & half_bit) && ((mant & rem_mask) || odd_bit)) ? 1u : 0u);
        return (uint16_t)(sign | rounded);
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    uint32_t half_bit = 0x00001000u;
    uint32_t odd_bit  = (mant >> 13) & 1u;
    uint32_t rounded  = mant + (((mant & half_bit) && ((mant & 0x00000FFFu) || odd_bit)) ? half_bit : 0u);
    if (rounded & 0x00800000u) {
        rounded = 0;
        exp += 1;
        if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (rounded >> 13));
}

/* ============================================================================
 * Canonical 128-Direction 600-Cell+8 + 1b Chi(4) Gain Codebook Initialization
 * ============================================================================ */

static void shc_init_once_impl(void) {
    double dirs[128][4];
    memset(dirs, 0, sizeof(dirs));
    int idx = 0;

    /* 1. 8 axis vertices (+-1, 0, 0, 0) */
    for (int i = 0; i < 4; ++i) {
        for (int s = -1; s <= 1; s += 2) {
            dirs[idx][i] = (double)s;
            idx += 1;
        }
    }

    /* 2. 16 half-integer hypercube vertices (+-1/2, +-1/2, +-1/2, +-1/2) */
    for (int s0 = -1; s0 <= 1; s0 += 2) {
        for (int s1 = -1; s1 <= 1; s1 += 2) {
            for (int s2 = -1; s2 <= 1; s2 += 2) {
                for (int s3 = -1; s3 <= 1; s3 += 2) {
                    dirs[idx][0] = 0.5 * (double)s0;
                    dirs[idx][1] = 0.5 * (double)s1;
                    dirs[idx][2] = 0.5 * (double)s2;
                    dirs[idx][3] = 0.5 * (double)s3;
                    idx += 1;
                }
            }
        }
    }

    /* 3. 96 golden-ratio even-permutation vertices of 2I subset S^3 */
    const double s5      = sqrt(5.0);
    const double phi     = 0.5 * (1.0 + s5);
    const double inv_phi = 0.5 * (s5 - 1.0);
    static const int even_perms[12][4] = {
        {0, 1, 2, 3}, {0, 2, 3, 1}, {0, 3, 1, 2},
        {1, 0, 3, 2}, {1, 2, 0, 3}, {1, 3, 2, 0},
        {2, 0, 1, 3}, {2, 1, 3, 0}, {2, 3, 0, 1},
        {3, 0, 2, 1}, {3, 1, 0, 2}, {3, 2, 1, 0}
    };
    for (int p = 0; p < 12; ++p) {
        for (int s0 = -1; s0 <= 1; s0 += 2) {
            for (int s1 = -1; s1 <= 1; s1 += 2) {
                for (int s2 = -1; s2 <= 1; s2 += 2) {
                    double base[4] = {
                        (double)s0 * 0.5 * phi,
                        (double)s1 * 0.5,
                        (double)s2 * 0.5 * inv_phi,
                        0.0
                    };
                    for (int k = 0; k < 4; ++k) {
                        dirs[idx][even_perms[p][k]] = base[k];
                    }
                    idx += 1;
                }
            }
        }
    }

    /* 4. +8 dual 120-cell deep-hole vertices */
    const double a = 7.0 + 3.0 * s5;
    const double b = 1.0 + s5;
    const double hole_norm = sqrt(a * a + 3.0 * b * b);
    static const int hole_signs[4][3] = {
        { 1,  1,  1},
        { 1, -1, -1},
        {-1,  1, -1},
        {-1, -1,  1}
    };
    for (int h = 0; h < 4; ++h) {
        double v[4] = {
            a / hole_norm,
            (double)hole_signs[h][0] * b / hole_norm,
            (double)hole_signs[h][1] * b / hole_norm,
            (double)hole_signs[h][2] * b / hole_norm
        };
        for (int k = 0; k < 4; ++k) dirs[idx][k] = v[k];
        idx += 1;
        for (int k = 0; k < 4; ++k) dirs[idx][k] = -v[k];
        idx += 1;
    }
    if (idx != 128) {
        g_shc_init_status = -1;
        return;
    }

    for (int d = 0; d < 128; ++d) {
        for (int k = 0; k < 4; ++k) {
            g_dirs_f64_as_f32[d][k] = (float)dirs[d][k];
        }
    }

    for (int gb = 0; gb <= 1; ++gb) {
        double gain = G_CHI4_GAINS[gb];
        for (int d = 0; d < 128; ++d) {
            int code = (gb << 7) | d;
            for (int k = 0; k < 4; ++k) {
                double val = gain * dirs[d][k];
                g_cb_f32[code][k] = (float)val;
                long qi = lrint(G_Q_SCALE * val);
                if (qi < -127L || qi > 127L) {
                    g_shc_init_status = -2;
                    return;
                }
                g_lut_i8[code][k]      = (int8_t)qi;
                g_lut_u8_p[k][code]    = (uint8_t)(qi + 128L);
            }
        }
    }

    g_shc_init_status = 0;
}

int shc_init(void) {
    if (pthread_once(&g_shc_init_once, shc_init_once_impl) != 0) {
        return -3;
    }
    return g_shc_init_status;
}

/* ============================================================================
 * Activation Quantizers & Weight Encoders / Dequantizers
 * ============================================================================ */

int shc_quantize_act_i8(const float *x, int cols, int8_t *out_q, float *out_scale) {
    if (x == NULL || out_q == NULL || out_scale == NULL || cols <= 0 || (cols % 4) != 0) return -1;
    float amax = 0.0f;
    for (int i = 0; i < cols; ++i) {
        float a = fabsf(x[i]);
        if (a > amax) amax = a;
    }
    if (!(amax > 0.0f)) {
        *out_scale = 0.0f;
        memset(out_q, 0, (size_t)cols);
        return 0;
    }
    double step = (double)amax / 127.0;
    *out_scale = amax / 127.0f;
    for (int i = 0; i < cols; ++i) {
        long q = lrint((double)x[i] / step);
        if (q > 127L)  q = 127L;
        if (q < -127L) q = -127L;
        out_q[i] = (int8_t)q;
    }
    return 0;
}

int shc_quantize_act_q8k(const float *x, int cols, shc_block_q8_K *out_q8) {
    if (x == NULL || out_q8 == NULL || cols <= 0) return -1;
    int nb = (cols + 255) / 256;
    for (int sb = 0; sb < nb; ++sb) {
        float blk[256];
        int valid = cols - 256 * sb;
        if (valid > 256) valid = 256;
        memcpy(blk, x + 256 * sb, (size_t)valid * sizeof(float));
        if (valid < 256) memset(blk + valid, 0, (size_t)(256 - valid) * sizeof(float));

        float amax = 0.0f;
        for (int i = 0; i < 256; ++i) {
            float a = fabsf(blk[i]);
            if (a > amax) amax = a;
        }
        if (!(amax > 0.0f)) {
            out_q8[sb].d = 0.0f;
            memset(out_q8[sb].qs, 0, 256);
            memset(out_q8[sb].bsums, 0, sizeof(out_q8[sb].bsums));
            continue;
        }
        double step = (double)amax / 127.0;
        out_q8[sb].d = amax / 127.0f;
        for (int g = 0; g < 16; ++g) {
            int16_t bsum = 0;
            for (int j = 0; j < 16; ++j) {
                long q = lrint((double)blk[16 * g + j] / step);
                if (q > 127L)  q = 127L;
                if (q < -127L) q = -127L;
                out_q8[sb].qs[16 * g + j] = (int8_t)q;
                bsum = (int16_t)(bsum + (int16_t)q);
            }
            out_q8[sb].bsums[g] = bsum;
        }
    }
    return 0;
}

int shc_encode_600cell(const float *W, int rows, int cols, uint8_t *out_packed, float *out_row_scales) {
    if (shc_init() != 0) return -2;
    if (W == NULL || out_packed == NULL || out_row_scales == NULL || rows <= 0 || cols <= 0 || (cols % 4) != 0) {
        return -1;
    }
    int n_grp = cols / 4;
    const float mid_gain = (float)(0.5 * (G_CHI4_GAINS[0] + G_CHI4_GAINS[1]));

    for (int r = 0; r < rows; ++r) {
        const float *w_row = W + (size_t)r * (size_t)cols;
        uint8_t *p_row = out_packed + (size_t)r * (size_t)n_grp;

        double sum_sq = 0.0;
        for (int j = 0; j < cols; ++j) {
            sum_sq += (double)w_row[j] * (double)w_row[j];
        }
        double rms = sqrt(sum_sq / (double)cols);
        if (!(rms > 0.0)) {
            memset(p_row, 0, (size_t)n_grp);
            out_row_scales[r] = 0.0f;
            continue;
        }
        float inv_rms = (float)(1.0 / rms);
        double num = 0.0, den = 0.0;

        for (int g = 0; g < n_grp; ++g) {
            float w0 = w_row[4 * g + 0] * inv_rms;
            float w1 = w_row[4 * g + 1] * inv_rms;
            float w2 = w_row[4 * g + 2] * inv_rms;
            float w3 = w_row[4 * g + 3] * inv_rms;

            int   best_d   = 0;
            float best_dot = -1e30f;
            for (int d = 0; d < 128; ++d) {
                const float *u = g_dirs_f64_as_f32[d];
                float dot = w0 * u[0] + w1 * u[1] + w2 * u[2] + w3 * u[3];
                if (dot > best_dot) {
                    best_dot = dot;
                    best_d   = d;
                }
            }
            int gb = (best_dot >= mid_gain) ? 1 : 0;
            uint8_t code = (uint8_t)((gb << 7) | best_d);
            p_row[g] = code;

            const int8_t *qi = g_lut_i8[code];
            for (int k = 0; k < 4; ++k) {
                double qv = (double)qi[k];
                num += (double)w_row[4 * g + k] * qv;
                den += qv * qv;
            }
        }
        out_row_scales[r] = (den > 0.0 && num > 0.0) ? (float)(num / den) : (float)(rms / G_Q_SCALE);
    }
    return 0;
}

int shc_dequantize_600cell(const uint8_t *packed, const float *row_scales, int rows, int cols, float *out_W) {
    if (shc_init() != 0) return -2;
    if (packed == NULL || row_scales == NULL || out_W == NULL || rows <= 0 || cols <= 0 || (cols % 4) != 0) {
        return -1;
    }
    int n_grp = cols / 4;
    for (int r = 0; r < rows; ++r) {
        const uint8_t *p_row = packed + (size_t)r * (size_t)n_grp;
        float *dst = out_W + (size_t)r * (size_t)cols;
        float sc = row_scales[r];
        for (int g = 0; g < n_grp; ++g) {
            const int8_t *qi = g_lut_i8[p_row[g]];
            dst[4 * g + 0] = sc * (float)qi[0];
            dst[4 * g + 1] = sc * (float)qi[1];
            dst[4 * g + 2] = sc * (float)qi[2];
            dst[4 * g + 3] = sc * (float)qi[3];
        }
    }
    return 0;
}

int shc_encode_ternary_5trit(const float *W, int rows, int cols, uint8_t *out_packed, float *out_row_scales) {
    if (W == NULL || out_packed == NULL || out_row_scales == NULL || rows <= 0 || cols <= 0) return -1;
    int G = (cols + 4) / 5;
    for (int r = 0; r < rows; ++r) {
        const float *w_row = W + (size_t)r * (size_t)cols;
        uint8_t *p_row = out_packed + (size_t)r * (size_t)G;

        double sum_abs = 0.0;
        for (int j = 0; j < cols; ++j) sum_abs += fabs((double)w_row[j]);
        float tau = (float)(0.7 * (sum_abs / (double)cols));

        double num = 0.0, den = 0.0;
        for (int g = 0; g < G; ++g) {
            int base = 5 * g;
            int code = 0;
            int mult = 1;
            for (int k = 0; k < 5; ++k) {
                int trit = 0;
                if (base + k < cols) {
                    float v = w_row[base + k];
                    trit = (v > tau) ? 1 : ((v < -tau) ? -1 : 0);
                    num += (double)v * (double)trit;
                    den += (double)(trit * trit);
                }
                code += (trit + 1) * mult;
                mult *= 3;
            }
            p_row[g] = (uint8_t)code;
        }
        out_row_scales[r] = (den > 0.0 && num > 0.0) ? (float)(num / den) : 0.0f;
    }
    return 0;
}

#define SHC_TERNARY_STATES    243
#define SHC_TERNARY_LUT_SLOTS 256
#define SHC_TERNARY_TILE_G    24

static int shc_validate_ternary_5trit_packed(const uint8_t *packed, int rows, int cols) {
    if (packed == NULL || rows <= 0 || cols <= 0) return -1;
    size_t g_per_row = (size_t)((cols + 4) / 5);
    size_t total     = (size_t)rows * g_per_row;
    for (size_t i = 0; i < total; ++i) {
        if (packed[i] >= SHC_TERNARY_STATES) {
            return -5;
        }
    }
    return 0;
}

int shc_dequantize_ternary_5trit(const uint8_t *packed, const float *row_scales, int rows, int cols, float *out_W) {
    if (packed == NULL || row_scales == NULL || out_W == NULL || rows <= 0 || cols <= 0) return -1;
    if (shc_validate_ternary_5trit_packed(packed, rows, cols) != 0) return -5;
    int G = (cols + 4) / 5;
    for (int r = 0; r < rows; ++r) {
        const uint8_t *p_row = packed + (size_t)r * (size_t)G;
        float *dst = out_W + (size_t)r * (size_t)cols;
        float sc = row_scales[r];
        for (int g = 0; g < G; ++g) {
            int code = (int)p_row[g];
            int base = 5 * g;
            for (int k = 0; k < 5; ++k) {
                int trit = (code % 3) - 1;
                code /= 3;
                if (base + k < cols) {
                    dst[base + k] = sc * (float)trit;
                }
            }
        }
    }
    return 0;
}

static void shc_fit_ls_q2k_group(const float x[16], float *out_sc, float *out_off) {
    float xmin = 0.0f, xmax = 0.0f;
    double sx = 0.0;
    for (int i = 0; i < 16; ++i) {
        if (x[i] < xmin) xmin = x[i];
        if (x[i] > xmax) xmax = x[i];
        sx += (double)x[i];
    }
    float offset = -xmin;
    float scale  = (xmax + offset) / 3.0f;
    for (int it = 0; it < 2; ++it) {
        double sq = 0.0, sqq = 0.0, sqx = 0.0;
        for (int i = 0; i < 16; ++i) {
            double q = 0.0;
            if (scale > 0.0f) {
                q = (double)lrint(((double)x[i] + (double)offset) / (double)scale);
                if (q < 0.0) q = 0.0;
                if (q > 3.0) q = 3.0;
            }
            sq  += q;
            sqq += q * q;
            sqx += q * (double)x[i];
        }
        double det = 16.0 * sqq - sq * sq;
        float slope = (det > 0.0) ? (float)((16.0 * sqx - sq * sx) / det) : scale;
        float off   = (float)(((double)slope * sq - sx) / 16.0);
        if (off < 0.0f && sqq > 0.0) slope = (float)(sqx / sqq);
        scale  = (slope > 0.0f) ? slope : 0.0f;
        offset = (off > 0.0f) ? off : 0.0f;
    }
    *out_sc  = scale;
    *out_off = offset;
}

int shc_encode_q2k(const float *W, int rows, int cols, shc_block_q2_K *out_blocks) {
    if (W == NULL || out_blocks == NULL || rows <= 0 || cols <= 0) return -1;
    int nb = (cols + 255) / 256;
    for (int r = 0; r < rows; ++r) {
        const float *w_row = W + (size_t)r * (size_t)cols;
        for (int sb = 0; sb < nb; ++sb) {
            float blk[256];
            int valid = cols - 256 * sb;
            if (valid > 256) valid = 256;
            memcpy(blk, w_row + 256 * sb, (size_t)valid * sizeof(float));
            if (valid < 256) memset(blk + valid, 0, (size_t)(256 - valid) * sizeof(float));

            float sc_raw[16], off_raw[16];
            float max_sc = 0.0f, max_off = 0.0f;
            for (int g = 0; g < 16; ++g) {
                shc_fit_ls_q2k_group(blk + 16 * g, &sc_raw[g], &off_raw[g]);
                if (sc_raw[g] > max_sc) max_sc = sc_raw[g];
                if (off_raw[g] > max_off) max_off = off_raw[g];
            }
            uint16_t d_h  = shc_fp32_to_fp16(max_sc / 15.0f);
            uint16_t dm_h = shc_fp32_to_fp16(max_off / 15.0f);
            float d_f     = shc_fp16_to_fp32(d_h);
            float dm_f    = shc_fp16_to_fp32(dm_h);

            shc_block_q2_K *b = &out_blocks[(size_t)r * (size_t)nb + (size_t)sb];
            b->d    = d_h;
            b->dmin = dm_h;
            uint8_t q_codes[256];
            for (int g = 0; g < 16; ++g) {
                long qs = (d_f > 0.0f) ? lrint((double)sc_raw[g] / (double)d_f) : 0L;
                long qm = (dm_f > 0.0f) ? lrint((double)off_raw[g] / (double)dm_f) : 0L;
                if (qs < 0L) qs = 0L;
                if (qs > 15L) qs = 15L;
                if (qm < 0L) qm = 0L;
                if (qm > 15L) qm = 15L;
                b->scales[g] = (uint8_t)((qs & 0x0FL) | ((qm & 0x0FL) << 4));
                float dg = d_f * (float)qs;
                float mg = dm_f * (float)qm;
                for (int l = 0; l < 16; ++l) {
                    long qc = (dg > 0.0f) ? lrint(((double)blk[16 * g + l] + (double)mg) / (double)dg) : 0L;
                    if (qc < 0L) qc = 0L;
                    if (qc > 3L) qc = 3L;
                    q_codes[16 * g + l] = (uint8_t)qc;
                }
            }
            memset(b->qs, 0, 64);
            for (int half = 0; half < 2; ++half) {
                for (int s = 0; s < 4; ++s) {
                    for (int l = 0; l < 32; ++l) {
                        b->qs[32 * half + l] |= (uint8_t)((q_codes[128 * half + 32 * s + l] & 3u) << (2 * s));
                    }
                }
            }
        }
    }
    return 0;
}

int shc_dequantize_q2k(const shc_block_q2_K *blocks, int rows, int cols, float *out_W) {
    if (blocks == NULL || out_W == NULL || rows <= 0 || cols <= 0) return -1;
    int nb = (cols + 255) / 256;
    float tmp[256];
    for (int r = 0; r < rows; ++r) {
        float *dst_row = out_W + (size_t)r * (size_t)cols;
        for (int sb = 0; sb < nb; ++sb) {
            const shc_block_q2_K *b = &blocks[(size_t)r * (size_t)nb + (size_t)sb];
            int valid = cols - 256 * sb;
            if (valid > 256) valid = 256;
            float *dst = (valid == 256) ? (dst_row + 256 * sb) : tmp;

            float d    = shc_fp16_to_fp32(b->d);
            float dmin = shc_fp16_to_fp32(b->dmin);
            const uint8_t *q = b->qs;
            int is = 0;
            for (int n = 0; n < 256; n += 128) {
                int shift = 0;
                for (int j = 0; j < 4; ++j) {
                    uint8_t sc0 = b->scales[is++];
                    float dl0 = d * (float)(sc0 & 0x0Fu), ml0 = dmin * (float)(sc0 >> 4);
                    for (int l = 0; l < 16; ++l) dst[n + 32 * j + l] = dl0 * (float)((q[l] >> shift) & 3u) - ml0;
                    uint8_t sc1 = b->scales[is++];
                    float dl1 = d * (float)(sc1 & 0x0Fu), ml1 = dmin * (float)(sc1 >> 4);
                    for (int l = 0; l < 16; ++l) dst[n + 32 * j + 16 + l] = dl1 * (float)((q[l + 16] >> shift) & 3u) - ml1;
                    shift += 2;
                }
                q += 32;
            }
            if (valid < 256) memcpy(dst_row + 256 * sb, tmp, (size_t)valid * sizeof(float));
        }
    }
    return 0;
}

/* ============================================================================
 * Core Row-Range Kernels:
 *   1. 600-Cell+8 (1 KiB Register/L1 LUT, AVX-512 VBMI vpermt2b + VNNI vpdpbusd)
 *   2. Hone-0 Ternary 5-Trit L1d-Tiled SRAM LUT (23.3 KiB L1 LUT)
 *   3. Stock Q2_K (84 B / 256w AVX-512 VNNI)
 * ============================================================================ */

#define SHC_MAX_COLS 8192
#define SHC_MAX_GRPS (SHC_MAX_COLS / 4)

typedef struct {
    _Alignas(64) int8_t x_plane[4][SHC_MAX_GRPS + 64];
    int32_t             x_sum;
    int                 n_grp;
    int                 n_chunks;
    float               x_scale;
} shc_prepped_act_600;

#if SHC_HAS_AVX512_VBMI_VNNI
static void prep_act_600cell(const int8_t *x_q, int cols, float x_scale, shc_prepped_act_600 *out) {
    int n_grp    = cols / 4;
    int n_chunks = (n_grp + 63) / 64;
    int padded_g = n_chunks * 64;
    out->n_grp    = n_grp;
    out->n_chunks = n_chunks;
    out->x_scale  = x_scale;

    int32_t s = 0;
    for (int g = 0; g < n_grp; ++g) {
        int8_t v0 = x_q[4 * g + 0];
        int8_t v1 = x_q[4 * g + 1];
        int8_t v2 = x_q[4 * g + 2];
        int8_t v3 = x_q[4 * g + 3];
        out->x_plane[0][g] = v0;
        out->x_plane[1][g] = v1;
        out->x_plane[2][g] = v2;
        out->x_plane[3][g] = v3;
        s += (int32_t)v0 + (int32_t)v1 + (int32_t)v2 + (int32_t)v3;
    }
    if (padded_g > n_grp) {
        size_t pad_len = (size_t)(padded_g - n_grp);
        for (int p = 0; p < 4; ++p) {
            memset(out->x_plane[p] + n_grp, 0, pad_len);
        }
    }
    out->x_sum = s;
}
#endif

static void rows_600cell_scalar(
    const uint8_t *packed,
    const float   *row_scales,
    const int8_t  *x_q,
    float          x_scale,
    int            cols,
    int            r_begin,
    int            r_end,
    float         *y
) {
    int n_grp = cols / 4;
    for (int r = r_begin; r < r_end; ++r) {
        const uint8_t *p_row = packed + (size_t)r * (size_t)n_grp;
        int32_t dot = 0;
        for (int g = 0; g < n_grp; ++g) {
            const int8_t *qi = g_lut_i8[p_row[g]];
            dot += (int32_t)qi[0] * (int32_t)x_q[4 * g + 0]
                 + (int32_t)qi[1] * (int32_t)x_q[4 * g + 1]
                 + (int32_t)qi[2] * (int32_t)x_q[4 * g + 2]
                 + (int32_t)qi[3] * (int32_t)x_q[4 * g + 3];
        }
        y[r] = (row_scales[r] * x_scale) * (float)dot;
    }
}

#if SHC_HAS_AVX512_VBMI_VNNI

#define SHC_STEP_1ROW_PLANE(acc, idx_v, hi_m, xp_v, t0, t1, t2, t3)                   \
    do {                                                                              \
        __m512i w_lo = _mm512_permutex2var_epi8((t0), (idx_v), (t1));                 \
        __m512i w_hi = _mm512_permutex2var_epi8((t2), (idx_v), (t3));                 \
        __m512i w_u8 = _mm512_mask_blend_epi8((hi_m), w_lo, w_hi);                    \
        (acc) = _mm512_dpbusd_epi32((acc), w_u8, (xp_v));                             \
    } while (0)

static void rows_600cell_avx512(
    const uint8_t             *packed,
    const float               *row_scales,
    const shc_prepped_act_600 *xp,
    int                        r_begin,
    int                        r_end,
    float                     *y
) {
    /* Load the entire 1,024 B (1.000 KiB) 600-cell+8 codebook into 16 ZMM registers! */
    const __m512i t0_0 = _mm512_load_si512((const __m512i *)(g_lut_u8_p[0] +   0));
    const __m512i t0_1 = _mm512_load_si512((const __m512i *)(g_lut_u8_p[0] +  64));
    const __m512i t0_2 = _mm512_load_si512((const __m512i *)(g_lut_u8_p[0] + 128));
    const __m512i t0_3 = _mm512_load_si512((const __m512i *)(g_lut_u8_p[0] + 192));

    const __m512i t1_0 = _mm512_load_si512((const __m512i *)(g_lut_u8_p[1] +   0));
    const __m512i t1_1 = _mm512_load_si512((const __m512i *)(g_lut_u8_p[1] +  64));
    const __m512i t1_2 = _mm512_load_si512((const __m512i *)(g_lut_u8_p[1] + 128));
    const __m512i t1_3 = _mm512_load_si512((const __m512i *)(g_lut_u8_p[1] + 192));

    const __m512i t2_0 = _mm512_load_si512((const __m512i *)(g_lut_u8_p[2] +   0));
    const __m512i t2_1 = _mm512_load_si512((const __m512i *)(g_lut_u8_p[2] +  64));
    const __m512i t2_2 = _mm512_load_si512((const __m512i *)(g_lut_u8_p[2] + 128));
    const __m512i t2_3 = _mm512_load_si512((const __m512i *)(g_lut_u8_p[2] + 192));

    const __m512i t3_0 = _mm512_load_si512((const __m512i *)(g_lut_u8_p[3] +   0));
    const __m512i t3_1 = _mm512_load_si512((const __m512i *)(g_lut_u8_p[3] +  64));
    const __m512i t3_2 = _mm512_load_si512((const __m512i *)(g_lut_u8_p[3] + 128));
    const __m512i t3_3 = _mm512_load_si512((const __m512i *)(g_lut_u8_p[3] + 192));

    const int n_grp      = xp->n_grp;
    const int full_bytes = (n_grp / 64) * 64;
    const int tail_rem   = n_grp - full_bytes;
    const __mmask64 tail_mask = (tail_rem > 0) ? ((1ULL << tail_rem) - 1ULL) : 0ULL;
    const int32_t bias_corr   = 128 * xp->x_sum;
    const float   x_sc        = xp->x_scale;

    int r = r_begin;
    for (; r + 3 < r_end; r += 4) {
        const uint8_t *r0 = packed + (size_t)(r + 0) * (size_t)n_grp;
        const uint8_t *r1 = packed + (size_t)(r + 1) * (size_t)n_grp;
        const uint8_t *r2 = packed + (size_t)(r + 2) * (size_t)n_grp;
        const uint8_t *r3 = packed + (size_t)(r + 3) * (size_t)n_grp;

        __m512i acc0 = _mm512_setzero_si512();
        __m512i acc1 = _mm512_setzero_si512();
        __m512i acc2 = _mm512_setzero_si512();
        __m512i acc3 = _mm512_setzero_si512();

        for (int g = 0; g < full_bytes; g += 64) {
            __m512i xp0 = _mm512_load_si512((const __m512i *)(xp->x_plane[0] + g));
            __m512i xp1 = _mm512_load_si512((const __m512i *)(xp->x_plane[1] + g));
            __m512i xp2 = _mm512_load_si512((const __m512i *)(xp->x_plane[2] + g));
            __m512i xp3 = _mm512_load_si512((const __m512i *)(xp->x_plane[3] + g));

            __m512i idx0 = _mm512_loadu_si512((const __m512i *)(r0 + g));
            __mmask64 h0 = _mm512_movepi8_mask(idx0);
            SHC_STEP_1ROW_PLANE(acc0, idx0, h0, xp0, t0_0, t0_1, t0_2, t0_3);
            SHC_STEP_1ROW_PLANE(acc0, idx0, h0, xp1, t1_0, t1_1, t1_2, t1_3);
            SHC_STEP_1ROW_PLANE(acc0, idx0, h0, xp2, t2_0, t2_1, t2_2, t2_3);
            SHC_STEP_1ROW_PLANE(acc0, idx0, h0, xp3, t3_0, t3_1, t3_2, t3_3);

            __m512i idx1 = _mm512_loadu_si512((const __m512i *)(r1 + g));
            __mmask64 h1 = _mm512_movepi8_mask(idx1);
            SHC_STEP_1ROW_PLANE(acc1, idx1, h1, xp0, t0_0, t0_1, t0_2, t0_3);
            SHC_STEP_1ROW_PLANE(acc1, idx1, h1, xp1, t1_0, t1_1, t1_2, t1_3);
            SHC_STEP_1ROW_PLANE(acc1, idx1, h1, xp2, t2_0, t2_1, t2_2, t2_3);
            SHC_STEP_1ROW_PLANE(acc1, idx1, h1, xp3, t3_0, t3_1, t3_2, t3_3);

            __m512i idx2 = _mm512_loadu_si512((const __m512i *)(r2 + g));
            __mmask64 h2 = _mm512_movepi8_mask(idx2);
            SHC_STEP_1ROW_PLANE(acc2, idx2, h2, xp0, t0_0, t0_1, t0_2, t0_3);
            SHC_STEP_1ROW_PLANE(acc2, idx2, h2, xp1, t1_0, t1_1, t1_2, t1_3);
            SHC_STEP_1ROW_PLANE(acc2, idx2, h2, xp2, t2_0, t2_1, t2_2, t2_3);
            SHC_STEP_1ROW_PLANE(acc2, idx2, h2, xp3, t3_0, t3_1, t3_2, t3_3);

            __m512i idx3 = _mm512_loadu_si512((const __m512i *)(r3 + g));
            __mmask64 h3 = _mm512_movepi8_mask(idx3);
            SHC_STEP_1ROW_PLANE(acc3, idx3, h3, xp0, t0_0, t0_1, t0_2, t0_3);
            SHC_STEP_1ROW_PLANE(acc3, idx3, h3, xp1, t1_0, t1_1, t1_2, t1_3);
            SHC_STEP_1ROW_PLANE(acc3, idx3, h3, xp2, t2_0, t2_1, t2_2, t2_3);
            SHC_STEP_1ROW_PLANE(acc3, idx3, h3, xp3, t3_0, t3_1, t3_2, t3_3);
        }

        if (tail_rem > 0) {
            __m512i xp0 = _mm512_load_si512((const __m512i *)(xp->x_plane[0] + full_bytes));
            __m512i xp1 = _mm512_load_si512((const __m512i *)(xp->x_plane[1] + full_bytes));
            __m512i xp2 = _mm512_load_si512((const __m512i *)(xp->x_plane[2] + full_bytes));
            __m512i xp3 = _mm512_load_si512((const __m512i *)(xp->x_plane[3] + full_bytes));

            __m512i idx0 = _mm512_maskz_loadu_epi8(tail_mask, r0 + full_bytes);
            __mmask64 h0 = _mm512_movepi8_mask(idx0);
            SHC_STEP_1ROW_PLANE(acc0, idx0, h0, xp0, t0_0, t0_1, t0_2, t0_3);
            SHC_STEP_1ROW_PLANE(acc0, idx0, h0, xp1, t1_0, t1_1, t1_2, t1_3);
            SHC_STEP_1ROW_PLANE(acc0, idx0, h0, xp2, t2_0, t2_1, t2_2, t2_3);
            SHC_STEP_1ROW_PLANE(acc0, idx0, h0, xp3, t3_0, t3_1, t3_2, t3_3);

            __m512i idx1 = _mm512_maskz_loadu_epi8(tail_mask, r1 + full_bytes);
            __mmask64 h1 = _mm512_movepi8_mask(idx1);
            SHC_STEP_1ROW_PLANE(acc1, idx1, h1, xp0, t0_0, t0_1, t0_2, t0_3);
            SHC_STEP_1ROW_PLANE(acc1, idx1, h1, xp1, t1_0, t1_1, t1_2, t1_3);
            SHC_STEP_1ROW_PLANE(acc1, idx1, h1, xp2, t2_0, t2_1, t2_2, t2_3);
            SHC_STEP_1ROW_PLANE(acc1, idx1, h1, xp3, t3_0, t3_1, t3_2, t3_3);

            __m512i idx2 = _mm512_maskz_loadu_epi8(tail_mask, r2 + full_bytes);
            __mmask64 h2 = _mm512_movepi8_mask(idx2);
            SHC_STEP_1ROW_PLANE(acc2, idx2, h2, xp0, t0_0, t0_1, t0_2, t0_3);
            SHC_STEP_1ROW_PLANE(acc2, idx2, h2, xp1, t1_0, t1_1, t1_2, t1_3);
            SHC_STEP_1ROW_PLANE(acc2, idx2, h2, xp2, t2_0, t2_1, t2_2, t2_3);
            SHC_STEP_1ROW_PLANE(acc2, idx2, h2, xp3, t3_0, t3_1, t3_2, t3_3);

            __m512i idx3 = _mm512_maskz_loadu_epi8(tail_mask, r3 + full_bytes);
            __mmask64 h3 = _mm512_movepi8_mask(idx3);
            SHC_STEP_1ROW_PLANE(acc3, idx3, h3, xp0, t0_0, t0_1, t0_2, t0_3);
            SHC_STEP_1ROW_PLANE(acc3, idx3, h3, xp1, t1_0, t1_1, t1_2, t1_3);
            SHC_STEP_1ROW_PLANE(acc3, idx3, h3, xp2, t2_0, t2_1, t2_2, t2_3);
            SHC_STEP_1ROW_PLANE(acc3, idx3, h3, xp3, t3_0, t3_1, t3_2, t3_3);
        }

        y[r + 0] = (row_scales[r + 0] * x_sc) * (float)(_mm512_reduce_add_epi32(acc0) - bias_corr);
        y[r + 1] = (row_scales[r + 1] * x_sc) * (float)(_mm512_reduce_add_epi32(acc1) - bias_corr);
        y[r + 2] = (row_scales[r + 2] * x_sc) * (float)(_mm512_reduce_add_epi32(acc2) - bias_corr);
        y[r + 3] = (row_scales[r + 3] * x_sc) * (float)(_mm512_reduce_add_epi32(acc3) - bias_corr);
    }

    for (; r < r_end; ++r) {
        const uint8_t *rp = packed + (size_t)r * (size_t)n_grp;
        __m512i acc = _mm512_setzero_si512();
        for (int g = 0; g < full_bytes; g += 64) {
            __m512i idx_v = _mm512_loadu_si512((const __m512i *)(rp + g));
            __mmask64 hm  = _mm512_movepi8_mask(idx_v);
            SHC_STEP_1ROW_PLANE(acc, idx_v, hm, _mm512_load_si512((const __m512i *)(xp->x_plane[0] + g)), t0_0, t0_1, t0_2, t0_3);
            SHC_STEP_1ROW_PLANE(acc, idx_v, hm, _mm512_load_si512((const __m512i *)(xp->x_plane[1] + g)), t1_0, t1_1, t1_2, t1_3);
            SHC_STEP_1ROW_PLANE(acc, idx_v, hm, _mm512_load_si512((const __m512i *)(xp->x_plane[2] + g)), t2_0, t2_1, t2_2, t2_3);
            SHC_STEP_1ROW_PLANE(acc, idx_v, hm, _mm512_load_si512((const __m512i *)(xp->x_plane[3] + g)), t3_0, t3_1, t3_2, t3_3);
        }
        if (tail_rem > 0) {
            __m512i idx_v = _mm512_maskz_loadu_epi8(tail_mask, rp + full_bytes);
            __mmask64 hm  = _mm512_movepi8_mask(idx_v);
            SHC_STEP_1ROW_PLANE(acc, idx_v, hm, _mm512_load_si512((const __m512i *)(xp->x_plane[0] + full_bytes)), t0_0, t0_1, t0_2, t0_3);
            SHC_STEP_1ROW_PLANE(acc, idx_v, hm, _mm512_load_si512((const __m512i *)(xp->x_plane[1] + full_bytes)), t1_0, t1_1, t1_2, t1_3);
            SHC_STEP_1ROW_PLANE(acc, idx_v, hm, _mm512_load_si512((const __m512i *)(xp->x_plane[2] + full_bytes)), t2_0, t2_1, t2_2, t2_3);
            SHC_STEP_1ROW_PLANE(acc, idx_v, hm, _mm512_load_si512((const __m512i *)(xp->x_plane[3] + full_bytes)), t3_0, t3_1, t3_2, t3_3);
        }
        y[r] = (row_scales[r] * x_sc) * (float)(_mm512_reduce_add_epi32(acc) - bias_corr);
    }
}

#endif /* SHC_HAS_AVX512_VBMI_VNNI */

/* Hone-0 Ternary 5-Trit L1d-Tiled SRAM LUT (exact hone_sram_lut.c layout, 256-slot bounds-safe rows) */

static inline void build_ternary5_lut_f32(float lut[SHC_TERNARY_LUT_SLOTS], const float *x, int base, int cols) {
    float v0 = (base + 0 < cols) ? x[base + 0] : 0.0f;
    float v1 = (base + 1 < cols) ? x[base + 1] : 0.0f;
    float v2 = (base + 2 < cols) ? x[base + 2] : 0.0f;
    float v3 = (base + 3 < cols) ? x[base + 3] : 0.0f;
    float v4 = (base + 4 < cols) ? x[base + 4] : 0.0f;

    float c0[3] = {-v0, 0.0f, v0};
    float c1[3] = {-v1, 0.0f, v1};
    float c2[3] = {-v2, 0.0f, v2};
    float c3[3] = {-v3, 0.0f, v3};
    float c4[3] = {-v4, 0.0f, v4};

    int idx = 0;
    for (int i4 = 0; i4 < 3; ++i4) {
        float s4 = c4[i4];
        for (int i3 = 0; i3 < 3; ++i3) {
            float s34 = s4 + c3[i3];
            for (int i2 = 0; i2 < 3; ++i2) {
                float s234 = s34 + c2[i2];
                for (int i1 = 0; i1 < 3; ++i1) {
                    float s1234 = s234 + c1[i1];
                    lut[idx + 0] = s1234 + c0[0];
                    lut[idx + 1] = s1234 + c0[1];
                    lut[idx + 2] = s1234 + c0[2];
                    idx += 3;
                }
            }
        }
    }
    for (int z = SHC_TERNARY_STATES; z < SHC_TERNARY_LUT_SLOTS; ++z) {
        lut[z] = 0.0f;
    }
}

static void rows_ternary_5trit_lut(
    const uint8_t *packed,
    const float   *row_scales,
    const float   *x,
    int            cols,
    int            r_begin,
    int            r_end,
    float         *y
) {
    int G = (cols + 4) / 5;
    float lut_tile[SHC_TERNARY_TILE_G][SHC_TERNARY_LUT_SLOTS];

    for (int r = r_begin; r < r_end; ++r) y[r] = 0.0f;

    for (int g0 = 0; g0 < G; g0 += SHC_TERNARY_TILE_G) {
        int tg_cnt = (g0 + SHC_TERNARY_TILE_G <= G) ? SHC_TERNARY_TILE_G : (G - g0);
        for (int tg = 0; tg < tg_cnt; ++tg) {
            build_ternary5_lut_f32(lut_tile[tg], x, (g0 + tg) * 5, cols);
        }

        int r = r_begin;
        for (; r + 3 < r_end; r += 4) {
            const uint8_t *r0 = packed + (size_t)(r + 0) * (size_t)G + g0;
            const uint8_t *r1 = packed + (size_t)(r + 1) * (size_t)G + g0;
            const uint8_t *r2 = packed + (size_t)(r + 2) * (size_t)G + g0;
            const uint8_t *r3 = packed + (size_t)(r + 3) * (size_t)G + g0;
            float a0 = y[r + 0], a1 = y[r + 1], a2 = y[r + 2], a3 = y[r + 3];
            int tg = 0;
            for (; tg + 3 < tg_cnt; tg += 4) {
                const float *l0 = lut_tile[tg + 0], *l1 = lut_tile[tg + 1];
                const float *l2 = lut_tile[tg + 2], *l3 = lut_tile[tg + 3];
                a0 += (l0[r0[tg + 0]] + l1[r0[tg + 1]]) + (l2[r0[tg + 2]] + l3[r0[tg + 3]]);
                a1 += (l0[r1[tg + 0]] + l1[r1[tg + 1]]) + (l2[r1[tg + 2]] + l3[r1[tg + 3]]);
                a2 += (l0[r2[tg + 0]] + l1[r2[tg + 1]]) + (l2[r2[tg + 2]] + l3[r2[tg + 3]]);
                a3 += (l0[r3[tg + 0]] + l1[r3[tg + 1]]) + (l2[r3[tg + 2]] + l3[r3[tg + 3]]);
            }
            for (; tg < tg_cnt; ++tg) {
                const float *lt = lut_tile[tg];
                a0 += lt[r0[tg]];
                a1 += lt[r1[tg]];
                a2 += lt[r2[tg]];
                a3 += lt[r3[tg]];
            }
            y[r + 0] = a0;
            y[r + 1] = a1;
            y[r + 2] = a2;
            y[r + 3] = a3;
        }
        for (; r < r_end; ++r) {
            const uint8_t *rp = packed + (size_t)r * (size_t)G + g0;
            float acc = y[r];
            for (int tg = 0; tg < tg_cnt; ++tg) acc += lut_tile[tg][rp[tg]];
            y[r] = acc;
        }
    }
    for (int r = r_begin; r < r_end; ++r) y[r] = y[r] * row_scales[r];
}

/* Steelmanned Q2_K Scalar & AVX-512 VNNI Baseline */
typedef struct {
    _Alignas(64) int8_t  x_raw[256];
    _Alignas(64) int8_t  x_q2[4][64];
    _Alignas(64) int16_t bs16[16];
    float                d;
} shc_prepped_q8k;

static void prep_q8k_sb(const shc_block_q8_K *xb, shc_prepped_q8k *out) {
    out->d = xb->d;
    memcpy(out->x_raw, xb->qs, 256);
    memcpy(out->bs16, xb->bsums, 16 * sizeof(int16_t));
    for (int s = 0; s < 4; ++s) {
        memcpy(out->x_q2[s] + 0,  xb->qs + 32 * s,       32);
        memcpy(out->x_q2[s] + 32, xb->qs + 128 + 32 * s, 32);
    }
}

static void rows_q2k_prepped(
    const shc_block_q2_K  *W_blocks,
    const shc_prepped_q8k *xp,
    int                    nb,
    int                    r_begin,
    int                    r_end,
    int                    use_simd,
    float                 *y
) {
    for (int r = r_begin; r < r_end; ++r) {
        const shc_block_q2_K *row_b = W_blocks + (size_t)r * (size_t)nb;
        float row_sum = 0.0f;
        for (int sb = 0; sb < nb; ++sb) {
            const shc_block_q2_K *wb = &row_b[sb];
            int32_t dot = 0, min_dot = 0;
#if SHC_HAS_AVX512_VBMI_VNNI
            if (use_simd) {
                __m128i raw16 = _mm_loadu_si128((const __m128i *)wb->scales);
                __m256i mn16  = _mm256_srli_epi16(_mm256_cvtepu8_epi16(raw16), 4);
                __m256i bs16  = _mm256_load_si256((const __m256i *)xp[sb].bs16);
                __m256i mprod = _mm256_madd_epi16(mn16, bs16);
                __m128i m128  = _mm_add_epi32(_mm256_castsi256_si128(mprod), _mm256_extracti128_si256(mprod, 1));
                m128 = _mm_add_epi32(m128, _mm_shuffle_epi32(m128, _MM_SHUFFLE(1, 0, 3, 2)));
                m128 = _mm_add_epi32(m128, _mm_shuffle_epi32(m128, _MM_SHUFFLE(2, 3, 0, 1)));
                min_dot = _mm_cvtsi128_si32(m128);

                __m512i sc32   = _mm512_cvtepu8_epi32(_mm_and_si128(raw16, _mm_set1_epi8(0x0F)));
                __m512i qb     = _mm512_loadu_si512((const __m512i *)wb->qs);
                const __m512i mask3  = _mm512_set1_epi8(3);
                const __m512i lo16_m = _mm512_set1_epi32(0x0000FFFF);
                const __m512i zero   = _mm512_setzero_si512();
                static const int32_t idx0_arr[16] = {0,0,0,0, 1,1,1,1, 8,8,8,8, 9,9,9,9};
                static const int32_t idx1_arr[16] = {2,2,2,2, 3,3,3,3, 10,10,10,10, 11,11,11,11};
                static const int32_t idx2_arr[16] = {4,4,4,4, 5,5,5,5, 12,12,12,12, 13,13,13,13};
                static const int32_t idx3_arr[16] = {6,6,6,6, 7,7,7,7, 14,14,14,14, 15,15,15,15};

                __m512i p0 = _mm512_dpbusd_epi32(zero, _mm512_and_si512(qb, mask3), _mm512_load_si512((const __m512i *)xp[sb].x_q2[0]));
                __m512i p1 = _mm512_dpbusd_epi32(zero, _mm512_and_si512(_mm512_srli_epi16(qb, 2), mask3), _mm512_load_si512((const __m512i *)xp[sb].x_q2[1]));
                __m512i p2 = _mm512_dpbusd_epi32(zero, _mm512_and_si512(_mm512_srli_epi16(qb, 4), mask3), _mm512_load_si512((const __m512i *)xp[sb].x_q2[2]));
                __m512i p3 = _mm512_dpbusd_epi32(zero, _mm512_and_si512(_mm512_srli_epi16(qb, 6), mask3), _mm512_load_si512((const __m512i *)xp[sb].x_q2[3]));

                __m512i p01 = _mm512_or_si512(_mm512_and_si512(p0, lo16_m), _mm512_slli_epi32(p1, 16));
                __m512i p23 = _mm512_or_si512(_mm512_and_si512(p2, lo16_m), _mm512_slli_epi32(p3, 16));

                __m512i s01 = _mm512_or_si512(
                    _mm512_permutexvar_epi32(_mm512_loadu_si512((const __m512i *)idx0_arr), sc32),
                    _mm512_slli_epi32(_mm512_permutexvar_epi32(_mm512_loadu_si512((const __m512i *)idx1_arr), sc32), 16)
                );
                __m512i s23 = _mm512_or_si512(
                    _mm512_permutexvar_epi32(_mm512_loadu_si512((const __m512i *)idx2_arr), sc32),
                    _mm512_slli_epi32(_mm512_permutexvar_epi32(_mm512_loadu_si512((const __m512i *)idx3_arr), sc32), 16)
                );
                __m512i acc = _mm512_dpwssd_epi32(zero, p01, s01);
                acc = _mm512_dpwssd_epi32(acc, p23, s23);
                dot = _mm512_reduce_add_epi32(acc);
            } else
#endif
            {
                (void)use_simd;
                for (int g = 0; g < 16; ++g) {
                    min_dot += (int32_t)(wb->scales[g] >> 4) * (int32_t)xp[sb].bs16[g];
                }
                for (int half = 0; half < 2; ++half) {
                    const uint8_t *q = wb->qs + 32 * half;
                    for (int s = 0; s < 4; ++s) {
                        int32_t s0 = (int32_t)(wb->scales[8 * half + 2 * s] & 0x0Fu);
                        int32_t s1 = (int32_t)(wb->scales[8 * half + 2 * s + 1] & 0x0Fu);
                        int32_t sub0 = 0, sub1 = 0;
                        const int8_t *x0 = xp[sb].x_raw + 128 * half + 32 * s;
                        for (int l = 0; l < 16; ++l) {
                            sub0 += (int32_t)((q[l]      >> (2 * s)) & 3u) * (int32_t)x0[l];
                            sub1 += (int32_t)((q[16 + l] >> (2 * s)) & 3u) * (int32_t)x0[16 + l];
                        }
                        dot += s0 * sub0 + s1 * sub1;
                    }
                }
            }
            float d     = shc_fp16_to_fp32(wb->d);
            float dmin  = shc_fp16_to_fp32(wb->dmin);
            float xd    = xp[sb].d;
            float pos_t = (d * xd) * (float)dot;
            float min_t = (dmin * xd) * (float)min_dot;
            row_sum = row_sum + (pos_t - min_t);
        }
        y[r] = row_sum;
    }
}

/* ============================================================================
 * Straggler-Free Leader-Rescue Lock-Free Pool (1T / 4T / 8T)
 *
 * Workers write only to thread-private scratch[worker_id] and publish tile
 * completion via release-CAS on tile_owner[ti]. The leader drains remaining
 * tiles and immediately rescues any tile held by an OS-preempted worker into
 * scratch[0] without waiting at an inter-layer barrier. All job descriptors
 * live in a pre-allocated ring/array until pthread_join completes.
 * ============================================================================ */

enum {
    SHC_MAX_THREADS = 8,
    SHC_MAX_TILES   = 512
};

typedef union {
    int8_t              x_i8[SHC_MAX_COLS];
    shc_prepped_act_600 xp600;
    shc_prepped_q8k     xp_q8k[32];
} shc_act_buf;

typedef struct {
    _Alignas(64) atomic_int         next_tile;
    _Alignas(64) atomic_int         tile_owner[SHC_MAX_TILES];
    int                             fmt;
    const uint8_t                  *packed;
    const float                    *row_scales;
    const int8_t                   *x_q;
    float                           x_scale;
    const shc_prepped_act_600      *xp600;
    const float                    *x_f32;
    const shc_prepped_q8k          *xp_q8k;
    int                             nb;
    int                             rows;
    int                             cols;
    int                             tile_rows;
    int                             n_tiles;
    int                             use_simd;
} shc_job;

typedef struct shc_pool shc_pool;

typedef struct {
    shc_pool *pool;
    int       id;
    pthread_t thread;
} shc_worker;

struct shc_pool {
    _Alignas(64) _Atomic(shc_job *) active;
    shc_job                         stop_sentinel;
    float                          *scratch;
    size_t                          scratch_stride;
    int                             n_threads;
    shc_worker                      workers[SHC_MAX_THREADS];
};

static void shc_compute_one_tile(const shc_job *job, float *dst_y, int ti) {
    int begin = ti * job->tile_rows;
    int end   = begin + job->tile_rows;
    if (end > job->rows) end = job->rows;

    if (job->fmt == SHC_FMT_600CELL_2BPW) {
#if SHC_HAS_AVX512_VBMI_VNNI
        if (job->use_simd) {
            rows_600cell_avx512(job->packed, job->row_scales, job->xp600, begin, end, dst_y);
            return;
        }
#endif
        rows_600cell_scalar(job->packed, job->row_scales, job->x_q, job->x_scale, job->cols, begin, end, dst_y);
    } else if (job->fmt == SHC_FMT_TERNARY_5TRIT) {
        rows_ternary_5trit_lut(job->packed, job->row_scales, job->x_f32, job->cols, begin, end, dst_y);
    } else if (job->fmt == SHC_FMT_Q2_K) {
        rows_q2k_prepped((const shc_block_q2_K *)job->packed, job->xp_q8k, job->nb, begin, end, job->use_simd, dst_y);
    }
}

static void shc_drain_job(shc_pool *pool, shc_job *job, int worker_id) {
    float *my_scratch = pool->scratch + (size_t)worker_id * pool->scratch_stride;
    for (;;) {
        if (worker_id != 0 && atomic_load_explicit(&pool->active, memory_order_acquire) != job) {
            break;
        }
        int ti = atomic_fetch_add_explicit(&job->next_tile, 1, memory_order_relaxed);
        if (ti >= job->n_tiles) break;
        if (atomic_load_explicit(&job->tile_owner[ti], memory_order_relaxed) != 0) continue;

        shc_compute_one_tile(job, my_scratch, ti);
        int unclaimed = 0;
        atomic_compare_exchange_strong_explicit(
            &job->tile_owner[ti], &unclaimed, worker_id + 1,
            memory_order_release, memory_order_relaxed
        );
    }
}

static void *shc_worker_loop(void *arg) {
    shc_worker *w = (shc_worker *)arg;
    shc_pool *pool = w->pool;
    shc_job *last = NULL;
    unsigned int idle_spins = 0;
    for (;;) {
        shc_job *cur = atomic_load_explicit(&pool->active, memory_order_acquire);
        if (cur == &pool->stop_sentinel) break;
        if (cur == NULL || cur == last) {
#if defined(__x86_64__) || defined(_M_X64)
            __builtin_ia32_pause();
#endif
            idle_spins += 1u;
            if ((idle_spins & 63u) == 0u) {
                sched_yield();
            }
            continue;
        }
        idle_spins = 0;
        shc_drain_job(pool, cur, w->id);
        last = cur;
    }
    return NULL;
}

static int shc_pool_init(shc_pool *pool, int n_threads, int max_rows) {
    memset(pool, 0, sizeof(*pool));
    atomic_init(&pool->active, NULL);
    pool->n_threads = n_threads;
    if (n_threads <= 1) return 1;

    size_t stride = (size_t)((max_rows + 15) & ~15);
    pool->scratch_stride = stride;
    pool->scratch = (float *)calloc((size_t)n_threads * stride, sizeof(float));
    if (pool->scratch == NULL) {
        pool->n_threads = 1;
        return 1;
    }

    int spawned = 1;
    for (int i = 1; i < n_threads; ++i) {
        pool->workers[i].pool = pool;
        pool->workers[i].id   = i;
        if (pthread_create(&pool->workers[i].thread, NULL, shc_worker_loop, &pool->workers[i]) != 0) {
            pool->n_threads = spawned;
            break;
        }
        spawned += 1;
    }
    return spawned;
}

static void shc_pool_destroy(shc_pool *pool, int spawned) {
    if (spawned > 1) {
        atomic_store_explicit(&pool->active, &pool->stop_sentinel, memory_order_release);
        for (int i = 1; i < spawned; ++i) {
            pthread_join(pool->workers[i].thread, NULL);
        }
    }
    free(pool->scratch);
    pool->scratch = NULL;
}

static void shc_pool_dispatch(shc_pool *pool, shc_job *job, float *out_y) {
    if (pool->n_threads <= 1) {
        for (int ti = 0; ti < job->n_tiles; ++ti) {
            shc_compute_one_tile(job, out_y, ti);
        }
        return;
    }
    atomic_init(&job->next_tile, 0);
    for (int ti = 0; ti < job->n_tiles; ++ti) {
        atomic_init(&job->tile_owner[ti], 0);
    }
    atomic_store_explicit(&pool->active, job, memory_order_release);
    shc_drain_job(pool, job, 0);

    float *leader_scratch = pool->scratch;
    for (int ti = 0; ti < job->n_tiles; ++ti) {
        int winner = atomic_load_explicit(&job->tile_owner[ti], memory_order_acquire);
        if (winner == 0) {
            shc_compute_one_tile(job, leader_scratch, ti);
            int unclaimed = 0;
            if (atomic_compare_exchange_strong_explicit(
                    &job->tile_owner[ti], &unclaimed, 1,
                    memory_order_release, memory_order_acquire)) {
                winner = 1;
            } else {
                winner = unclaimed;
            }
        }
        int begin = ti * job->tile_rows;
        int end   = begin + job->tile_rows;
        if (end > job->rows) end = job->rows;
        const float *src = pool->scratch + (size_t)(winner - 1) * pool->scratch_stride + begin;
        memcpy(out_y + begin, src, (size_t)(end - begin) * sizeof(float));
    }
}

int shc_gemv_600cell_i8(
    const uint8_t *packed,
    const float   *row_scales,
    const int8_t  *x_q,
    float          x_scale,
    float         *y,
    int            rows,
    int            cols,
    int            n_threads,
    int            use_simd
) {
    if (shc_init() != 0) return -2;
    if (packed == NULL || row_scales == NULL || x_q == NULL || y == NULL) return -1;
    if (rows <= 0 || cols <= 0 || cols > SHC_MAX_COLS || (cols % 4) != 0) return -1;
    if (n_threads < 1 || n_threads > SHC_MAX_THREADS) return -3;

#if SHC_HAS_AVX512_VBMI_VNNI
    _Alignas(64) shc_prepped_act_600 xp;
    if (use_simd) {
        prep_act_600cell(x_q, cols, x_scale, &xp);
    }
#endif

    if (n_threads == 1) {
#if SHC_HAS_AVX512_VBMI_VNNI
        if (use_simd) {
            rows_600cell_avx512(packed, row_scales, &xp, 0, rows, y);
            return 0;
        }
#endif
        rows_600cell_scalar(packed, row_scales, x_q, x_scale, cols, 0, rows, y);
        return 0;
    }

    int tile_r = (rows + SHC_MAX_TILES - 1) / SHC_MAX_TILES;
    if (tile_r < 32) tile_r = 32;
    shc_pool pool;
    int spawned = shc_pool_init(&pool, n_threads, rows);
    shc_job job;
    memset(&job, 0, sizeof(job));
    job.fmt        = SHC_FMT_600CELL_2BPW;
    job.packed     = packed;
    job.row_scales = row_scales;
    job.x_q        = x_q;
    job.x_scale    = x_scale;
#if SHC_HAS_AVX512_VBMI_VNNI
    job.xp600      = &xp;
#else
    job.xp600      = NULL;
#endif
    job.rows       = rows;
    job.cols       = cols;
    job.tile_rows  = tile_r;
    job.n_tiles    = (rows + tile_r - 1) / tile_r;
    job.use_simd   = use_simd;
    shc_pool_dispatch(&pool, &job, y);
    shc_pool_destroy(&pool, spawned);
    return 0;
}

int shc_gemv_ternary_5trit_f32(
    const uint8_t *packed,
    const float   *row_scales,
    const float   *x,
    float         *y,
    int            rows,
    int            cols,
    int            n_threads
) {
    if (packed == NULL || row_scales == NULL || x == NULL || y == NULL || rows <= 0 || cols <= 0) return -1;
    if (n_threads < 1 || n_threads > SHC_MAX_THREADS) return -3;
    if (shc_validate_ternary_5trit_packed(packed, rows, cols) != 0) return -5;
    if (n_threads == 1) {
        rows_ternary_5trit_lut(packed, row_scales, x, cols, 0, rows, y);
        return 0;
    }
    int tile_r = (rows + SHC_MAX_TILES - 1) / SHC_MAX_TILES;
    if (tile_r < 64) tile_r = 64;
    shc_pool pool;
    int spawned = shc_pool_init(&pool, n_threads, rows);
    shc_job job;
    memset(&job, 0, sizeof(job));
    job.fmt        = SHC_FMT_TERNARY_5TRIT;
    job.packed     = packed;
    job.row_scales = row_scales;
    job.x_f32      = x;
    job.rows       = rows;
    job.cols       = cols;
    job.tile_rows  = tile_r;
    job.n_tiles    = (rows + tile_r - 1) / tile_r;
    shc_pool_dispatch(&pool, &job, y);
    shc_pool_destroy(&pool, spawned);
    return 0;
}

int shc_gemv_q2k_q8k(
    const shc_block_q2_K *W_blocks,
    const shc_block_q8_K *x_q8,
    float                *y,
    int                   rows,
    int                   cols,
    int                   n_threads,
    int                   use_simd
) {
    if (W_blocks == NULL || x_q8 == NULL || y == NULL || rows <= 0 || cols <= 0) return -1;
    if (n_threads < 1 || n_threads > SHC_MAX_THREADS) return -3;
    int nb = (cols + 255) / 256;
    if (nb > 32) return -4;

    _Alignas(64) shc_prepped_q8k xp[32];
    for (int sb = 0; sb < nb; ++sb) prep_q8k_sb(&x_q8[sb], &xp[sb]);

    if (n_threads == 1) {
        rows_q2k_prepped(W_blocks, xp, nb, 0, rows, use_simd, y);
        return 0;
    }
    int tile_r = (rows + SHC_MAX_TILES - 1) / SHC_MAX_TILES;
    if (tile_r < 32) tile_r = 32;
    shc_pool pool;
    int spawned = shc_pool_init(&pool, n_threads, rows);
    shc_job job;
    memset(&job, 0, sizeof(job));
    job.fmt       = SHC_FMT_Q2_K;
    job.packed    = (const uint8_t *)W_blocks;
    job.xp_q8k    = xp;
    job.nb        = nb;
    job.rows      = rows;
    job.cols      = cols;
    job.tile_rows = tile_r;
    job.n_tiles   = (rows + tile_r - 1) / tile_r;
    job.use_simd  = use_simd;
    shc_pool_dispatch(&pool, &job, y);
    shc_pool_destroy(&pool, spawned);
    return 0;
}

static int cmp_double_asc(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da < db) ? -1 : ((da > db) ? 1 : 0);
}

static void run_single_suite_pass(
    shc_pool             *pool,
    shc_job              *jobs_base,
    shc_act_buf          *acts_base,
    int8_t               *xi8_base,
    const shc_layer_desc *layers,
    int                   n_layers,
    const float          *x_in,
    float                *y_scratch,
    int                   use_simd
) {
    shc_block_q8_K x_q8[32];

    for (int i = 0; i < n_layers; ++i) {
        const shc_layer_desc *ld = &layers[i];
        int tile_r = (ld->rows >= 4096) ? 256 : 64;
        if ((ld->rows + tile_r - 1) / tile_r > SHC_MAX_TILES) {
            tile_r = (ld->rows + SHC_MAX_TILES - 1) / SHC_MAX_TILES;
        }

        shc_job *job     = &jobs_base[i];
        shc_act_buf *act = &acts_base[i];
        int8_t *x_i8     = xi8_base + (size_t)i * SHC_MAX_COLS;

        job->fmt        = ld->fmt;
        job->packed     = ld->packed;
        job->row_scales = ld->row_scales;
        job->rows       = ld->rows;
        job->cols       = ld->cols;
        job->tile_rows  = tile_r;
        job->n_tiles    = (ld->rows + tile_r - 1) / tile_r;
        job->use_simd   = use_simd;

        if (ld->fmt == SHC_FMT_600CELL_2BPW) {
            float x_sc = 0.0f;
            shc_quantize_act_i8(x_in, ld->cols, x_i8, &x_sc);
#if SHC_HAS_AVX512_VBMI_VNNI
            if (use_simd) prep_act_600cell(x_i8, ld->cols, x_sc, &act->xp600);
            job->xp600   = &act->xp600;
#else
            job->xp600   = NULL;
#endif
            job->x_q     = x_i8;
            job->x_scale = x_sc;
        } else if (ld->fmt == SHC_FMT_TERNARY_5TRIT) {
            job->x_f32 = x_in;
        } else if (ld->fmt == SHC_FMT_Q2_K) {
            int nb = (ld->cols + 255) / 256;
            shc_quantize_act_q8k(x_in, ld->cols, x_q8);
            for (int sb = 0; sb < nb; ++sb) prep_q8k_sb(&x_q8[sb], &act->xp_q8k[sb]);
            job->xp_q8k = act->xp_q8k;
            job->nb     = nb;
        }

        shc_pool_dispatch(pool, job, y_scratch);
    }
}

double shc_bench_layer_suite_us(
    const shc_layer_desc *layers,
    int                   n_layers,
    const float          *x_in,
    float                *y_scratch,
    int                   n_threads,
    int                   use_simd,
    int                   warmup,
    int                   trials
) {
    if (shc_init() != 0) return -2.0;
    if (layers == NULL || x_in == NULL || y_scratch == NULL || n_layers <= 0 || trials <= 0 || warmup < 0) {
        return -1.0;
    }
    if (n_threads < 1 || n_threads > SHC_MAX_THREADS) return -3.0;
    int max_rows = 64;
    for (int i = 0; i < n_layers; ++i) {
        if (layers[i].rows <= 0 || layers[i].cols <= 0 || layers[i].cols > SHC_MAX_COLS) return -4.0;
        if (layers[i].packed == NULL) return -4.0;
        if (layers[i].fmt == SHC_FMT_600CELL_2BPW) {
            if (layers[i].row_scales == NULL || (layers[i].cols % 4) != 0) return -4.0;
        } else if (layers[i].fmt == SHC_FMT_TERNARY_5TRIT) {
            if (layers[i].row_scales == NULL) return -4.0;
            if (shc_validate_ternary_5trit_packed(layers[i].packed, layers[i].rows, layers[i].cols) != 0) {
                return -6.0;
            }
        } else if (layers[i].fmt == SHC_FMT_Q2_K) {
            /* Q2_K packs scales inside super-blocks */
        } else {
            return -4.0;
        }
        if (layers[i].rows > max_rows) max_rows = layers[i].rows;
    }

    int total_passes = warmup + trials;
    size_t total_jobs = (size_t)total_passes * (size_t)n_layers;
    double      *samples = (double *)malloc((size_t)trials * sizeof(double));
    shc_job     *jobs    = (shc_job *)aligned_alloc(64, ((total_jobs * sizeof(shc_job) + 63u) & ~63u));
    shc_act_buf *acts    = (shc_act_buf *)aligned_alloc(64, ((total_jobs * sizeof(shc_act_buf) + 63u) & ~63u));
    int8_t      *xi8_all = (int8_t *)malloc(total_jobs * SHC_MAX_COLS);
    if (samples == NULL || jobs == NULL || acts == NULL || xi8_all == NULL) {
        free(samples);
        free(jobs);
        free(acts);
        free(xi8_all);
        return -5.0;
    }
    memset(jobs, 0, total_jobs * sizeof(shc_job));

    shc_pool pool;
    int spawned = shc_pool_init(&pool, n_threads, max_rows);

    for (int w = 0; w < warmup; ++w) {
        size_t base = (size_t)w * (size_t)n_layers;
        run_single_suite_pass(&pool, jobs + base, acts + base, xi8_all + base * SHC_MAX_COLS, layers, n_layers, x_in, y_scratch, use_simd);
    }
    for (int t = 0; t < trials; ++t) {
        size_t base = (size_t)(warmup + t) * (size_t)n_layers;
        uint64_t t0 = shc_now_ns();
        run_single_suite_pass(&pool, jobs + base, acts + base, xi8_all + base * SHC_MAX_COLS, layers, n_layers, x_in, y_scratch, use_simd);
        uint64_t t1 = shc_now_ns();
        samples[t] = (double)(t1 - t0) * 1e-3;
    }

    shc_pool_destroy(&pool, spawned);
    free(jobs);
    free(acts);
    free(xi8_all);
    qsort(samples, (size_t)trials, sizeof(double), cmp_double_asc);
    double med = samples[trials / 2];
    free(samples);
    return med;
}
