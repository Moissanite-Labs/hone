/*
 * hone_sram_lut.c — Zero-dependency C11 SRAM-resident low-bit LUT matvec kernels for Hone.
 *
 * Implements:
 *   1. hone_fp32_matvec / hone_fp32_matmul
 *        Fast auto-vectorized FP32 reference baseline (4.00 bytes/weight).
 *   2. hone_bf16_matvec
 *        Fast BF16-to-FP32 bit-shift decode baseline (2.00 bytes/weight).
 *   3. hone_ternary_5pack_lut_matvec / hone_pack_ternary_5
 *        1.60 bits/weight base-3 packed ternary (5 trits/byte, 3^5 = 243 states)
 *        with L1d-tiled SRAM lookup tables (ZERO inner-loop multiplications, 20x less
 *        weight traffic than FP32, 10x less than BF16).
 *   4. hone_q2_4pack_lut_matvec / hone_pack_q2_4
 *        2.00 bits/weight 4-level spherical codebook (4 weights/byte, 256 states)
 *        with L1d-tiled SRAM lookup tables (ZERO inner-loop multiplications).
 *   5. hone_q4_2pack_matvec / hone_pack_q4_2
 *        4.00 bits/weight 16-level spherical codebook (2 weights/byte).
 *   6. hone_bench_matvec_loop
 *        Zero-Python-overhead repeated timing harness for accurate wall-clock throughput.
 *
 * Compile cleanly with:
 *   gcc -O3 -march=native -shared -fPIC -std=c11 -Wall -Wextra -o libhone_sram.so hone_sram_lut.c -lm
 */

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <stdlib.h>

/* Tile sizes chosen so LUT tile stays strictly inside L1d cache (< 25 KiB). */
#define TERNARY_STATES 243
#define TERNARY_TILE_G 24   /* 24 * 243 * 4 B = 23,328 B (< 24 KiB L1d) */

#define Q2_STATES 256
#define Q2_TILE_G 24        /* 24 * 256 * 4 B = 24,576 B (24 KiB L1d) */

/* -------------------------------------------------------------------------- */
/* 1. FP32 Reference Matvec (4-row unrolled, strict restrict for FMA/AVX)     */
/* -------------------------------------------------------------------------- */

void hone_fp32_matvec(
    const float *restrict W,
    const float *restrict x,
    float *restrict y,
    int M,
    int K
) {
    if (!W || !x || !y || M <= 0 || K <= 0) {
        return;
    }
    /* Explicit 8-lane accumulators allow GCC -O3 -march=native to emit 256-bit AVX2/FMA
       vector FMAs even under strict IEEE-754 semantics (fair, steelmanned FP32 baseline). */
    const int K8 = K & ~7;
    for (int m = 0; m < M; ++m) {
        const float *restrict wm = W + (size_t)m * (size_t)K;
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int k = 0; k < K8; k += 8) {
            for (int j = 0; j < 8; ++j) {
                acc[j] += wm[k + j] * x[k + j];
            }
        }
        float sum = (acc[0] + acc[1]) + (acc[2] + acc[3]) + (acc[4] + acc[5]) + (acc[6] + acc[7]);
        for (int k = K8; k < K; ++k) {
            sum += wm[k] * x[k];
        }
        y[m] = sum;
    }
}

void hone_fp32_matmul(
    const float *restrict W,
    const float *restrict X,
    float *restrict Y,
    int T,
    int M,
    int K
) {
    for (int t = 0; t < T; ++t) {
        hone_fp32_matvec(W, X + (size_t)t * (size_t)K, Y + (size_t)t * (size_t)M, M, K);
    }
}

/* -------------------------------------------------------------------------- */
/* 2. BF16 Baseline Matvec (2.00 bytes/weight, exact IEEE BF16 unpack)        */
/* -------------------------------------------------------------------------- */

static inline float bf16_to_f32(uint16_t bits) {
    uint32_t u = ((uint32_t)bits) << 16;
    float f;
    memcpy(&f, &u, sizeof(float));
    return f;
}

void hone_bf16_matvec(
    const uint16_t *restrict W_bf16,
    const float *restrict x,
    float *restrict y,
    int M,
    int K
) {
    if (!W_bf16 || !x || !y || M <= 0 || K <= 0) {
        return;
    }
    const int K8 = K & ~7;
    for (int m = 0; m < M; ++m) {
        const uint16_t *restrict wm = W_bf16 + (size_t)m * (size_t)K;
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int k = 0; k < K8; k += 8) {
            for (int j = 0; j < 8; ++j) {
                acc[j] += bf16_to_f32(wm[k + j]) * x[k + j];
            }
        }
        float sum = (acc[0] + acc[1]) + (acc[2] + acc[3]) + (acc[4] + acc[5]) + (acc[6] + acc[7]);
        for (int k = K8; k < K; ++k) {
            sum += bf16_to_f32(wm[k]) * x[k];
        }
        y[m] = sum;
    }
}

/* -------------------------------------------------------------------------- */
/* 3. Ternary 5-Trit-Per-Byte (1.60 bpw) Pack & L1d-Tiled SRAM LUT Matvec     */
/* -------------------------------------------------------------------------- */

void hone_pack_ternary_5(
    const int8_t *restrict q,
    uint8_t *restrict packed,
    int M,
    int K
) {
    if (!q || !packed || M <= 0 || K <= 0) {
        return;
    }
    const int G = (K + 4) / 5;
    for (int m = 0; m < M; ++m) {
        const int8_t *restrict qrow = q + (size_t)m * (size_t)K;
        uint8_t *restrict prow = packed + (size_t)m * (size_t)G;
        for (int g = 0; g < G; ++g) {
            const int base = g * 5;
            int code = 0;
            int mult = 1;
            for (int r = 0; r < 5; ++r) {
                int8_t v = (base + r < K) ? qrow[base + r] : 0;
                int t = (v < 0) ? 0 : ((v > 0) ? 2 : 1);
                code += t * mult;
                mult *= 3;
            }
            prow[g] = (uint8_t)code;
        }
    }
}

static inline void build_ternary5_lut(float *restrict lut, const float *restrict x, int base, int K) {
    const float v0 = (base + 0 < K) ? x[base + 0] : 0.0f;
    const float v1 = (base + 1 < K) ? x[base + 1] : 0.0f;
    const float v2 = (base + 2 < K) ? x[base + 2] : 0.0f;
    const float v3 = (base + 3 < K) ? x[base + 3] : 0.0f;
    const float v4 = (base + 4 < K) ? x[base + 4] : 0.0f;

    const float c0[3] = {-v0, 0.0f, v0};
    const float c1[3] = {-v1, 0.0f, v1};
    const float c2[3] = {-v2, 0.0f, v2};
    const float c3[3] = {-v3, 0.0f, v3};
    const float c4[3] = {-v4, 0.0f, v4};

    int idx = 0;
    for (int i4 = 0; i4 < 3; ++i4) {
        const float s4 = c4[i4];
        for (int i3 = 0; i3 < 3; ++i3) {
            const float s34 = s4 + c3[i3];
            for (int i2 = 0; i2 < 3; ++i2) {
                const float s234 = s34 + c2[i2];
                for (int i1 = 0; i1 < 3; ++i1) {
                    const float s1234 = s234 + c1[i1];
                    lut[idx + 0] = s1234 + c0[0];
                    lut[idx + 1] = s1234 + c0[1];
                    lut[idx + 2] = s1234 + c0[2];
                    idx += 3;
                }
            }
        }
    }
}

void hone_ternary_5pack_lut_matvec(
    const uint8_t *restrict packed,
    const float *restrict row_scale,
    const float *restrict x,
    float *restrict y,
    int M,
    int K
) {
    if (!packed || !row_scale || !x || !y || M <= 0 || K <= 0) {
        return;
    }
    const int G = (K + 4) / 5;
    float lut_tile[TERNARY_TILE_G][TERNARY_STATES];

    memset(y, 0, (size_t)M * sizeof(float));

    for (int g0 = 0; g0 < G; g0 += TERNARY_TILE_G) {
        const int tg_cnt = (g0 + TERNARY_TILE_G <= G) ? TERNARY_TILE_G : (G - g0);
        for (int tg = 0; tg < tg_cnt; ++tg) {
            build_ternary5_lut(lut_tile[tg], x, (g0 + tg) * 5, K);
        }

        int m = 0;
        for (; m + 3 < M; m += 4) {
            const uint8_t *restrict r0 = packed + (size_t)(m + 0) * (size_t)G + g0;
            const uint8_t *restrict r1 = packed + (size_t)(m + 1) * (size_t)G + g0;
            const uint8_t *restrict r2 = packed + (size_t)(m + 2) * (size_t)G + g0;
            const uint8_t *restrict r3 = packed + (size_t)(m + 3) * (size_t)G + g0;
            float a0 = y[m + 0];
            float a1 = y[m + 1];
            float a2 = y[m + 2];
            float a3 = y[m + 3];
            int tg = 0;
            for (; tg + 3 < tg_cnt; tg += 4) {
                const float *restrict l0 = lut_tile[tg + 0];
                const float *restrict l1 = lut_tile[tg + 1];
                const float *restrict l2 = lut_tile[tg + 2];
                const float *restrict l3 = lut_tile[tg + 3];
                a0 += (l0[r0[tg + 0]] + l1[r0[tg + 1]]) + (l2[r0[tg + 2]] + l3[r0[tg + 3]]);
                a1 += (l0[r1[tg + 0]] + l1[r1[tg + 1]]) + (l2[r1[tg + 2]] + l3[r1[tg + 3]]);
                a2 += (l0[r2[tg + 0]] + l1[r2[tg + 1]]) + (l2[r2[tg + 2]] + l3[r2[tg + 3]]);
                a3 += (l0[r3[tg + 0]] + l1[r3[tg + 1]]) + (l2[r3[tg + 2]] + l3[r3[tg + 3]]);
            }
            for (; tg < tg_cnt; ++tg) {
                const float *restrict lt = lut_tile[tg];
                a0 += lt[r0[tg]];
                a1 += lt[r1[tg]];
                a2 += lt[r2[tg]];
                a3 += lt[r3[tg]];
            }
            y[m + 0] = a0;
            y[m + 1] = a1;
            y[m + 2] = a2;
            y[m + 3] = a3;
        }
        for (; m < M; ++m) {
            const uint8_t *restrict rm = packed + (size_t)m * (size_t)G + g0;
            float acc = y[m];
            for (int tg = 0; tg < tg_cnt; ++tg) {
                acc += lut_tile[tg][rm[tg]];
            }
            y[m] = acc;
        }
    }

    for (int m = 0; m < M; ++m) {
        y[m] *= row_scale[m];
    }
}

void hone_ternary_5pack_lut_matmul(
    const uint8_t *restrict packed,
    const float *restrict row_scale,
    const float *restrict X,
    float *restrict Y,
    int T,
    int M,
    int K
) {
    for (int t = 0; t < T; ++t) {
        hone_ternary_5pack_lut_matvec(
            packed, row_scale,
            X + (size_t)t * (size_t)K,
            Y + (size_t)t * (size_t)M,
            M, K
        );
    }
}

/* -------------------------------------------------------------------------- */
/* 4. 2-Bit Spherical Codebook (4 weights/byte, 2.00 bpw) L1d SRAM LUT        */
/* -------------------------------------------------------------------------- */

void hone_pack_q2_4(
    const uint8_t *restrict q_idx,
    uint8_t *restrict packed,
    int M,
    int K
) {
    if (!q_idx || !packed || M <= 0 || K <= 0) {
        return;
    }
    const int G = (K + 3) / 4;
    for (int m = 0; m < M; ++m) {
        const uint8_t *restrict qrow = q_idx + (size_t)m * (size_t)K;
        uint8_t *restrict prow = packed + (size_t)m * (size_t)G;
        for (int g = 0; g < G; ++g) {
            const int base = g * 4;
            uint8_t c0 = (base + 0 < K) ? (qrow[base + 0] & 3u) : 0u;
            uint8_t c1 = (base + 1 < K) ? (qrow[base + 1] & 3u) : 0u;
            uint8_t c2 = (base + 2 < K) ? (qrow[base + 2] & 3u) : 0u;
            uint8_t c3 = (base + 3 < K) ? (qrow[base + 3] & 3u) : 0u;
            prow[g] = (uint8_t)(c0 | (c1 << 2) | (c2 << 4) | (c3 << 6));
        }
    }
}

static inline void build_q2_lut(
    float *restrict lut,
    const float *restrict cb,
    const float *restrict x,
    int base,
    int K
) {
    const float v0 = (base + 0 < K) ? x[base + 0] : 0.0f;
    const float v1 = (base + 1 < K) ? x[base + 1] : 0.0f;
    const float v2 = (base + 2 < K) ? x[base + 2] : 0.0f;
    const float v3 = (base + 3 < K) ? x[base + 3] : 0.0f;

    float c0[4], c1[4], c2[4], c3[4];
    for (int i = 0; i < 4; ++i) {
        c0[i] = cb[i] * v0;
        c1[i] = cb[i] * v1;
        c2[i] = cb[i] * v2;
        c3[i] = cb[i] * v3;
    }

    int idx = 0;
    for (int i3 = 0; i3 < 4; ++i3) {
        const float s3 = c3[i3];
        for (int i2 = 0; i2 < 4; ++i2) {
            const float s23 = s3 + c2[i2];
            for (int i1 = 0; i1 < 4; ++i1) {
                const float s123 = s23 + c1[i1];
                lut[idx + 0] = s123 + c0[0];
                lut[idx + 1] = s123 + c0[1];
                lut[idx + 2] = s123 + c0[2];
                lut[idx + 3] = s123 + c0[3];
                idx += 4;
            }
        }
    }
}

void hone_q2_4pack_lut_matvec(
    const uint8_t *restrict packed,
    const float *restrict codebook4,
    const float *restrict row_scale,
    const float *restrict x,
    float *restrict y,
    int M,
    int K
) {
    if (!packed || !codebook4 || !row_scale || !x || !y || M <= 0 || K <= 0) {
        return;
    }
    const int G = (K + 3) / 4;
    float lut_tile[Q2_TILE_G][Q2_STATES];

    memset(y, 0, (size_t)M * sizeof(float));

    for (int g0 = 0; g0 < G; g0 += Q2_TILE_G) {
        const int tg_cnt = (g0 + Q2_TILE_G <= G) ? Q2_TILE_G : (G - g0);
        for (int tg = 0; tg < tg_cnt; ++tg) {
            build_q2_lut(lut_tile[tg], codebook4, x, (g0 + tg) * 4, K);
        }

        int m = 0;
        for (; m + 3 < M; m += 4) {
            const uint8_t *restrict r0 = packed + (size_t)(m + 0) * (size_t)G + g0;
            const uint8_t *restrict r1 = packed + (size_t)(m + 1) * (size_t)G + g0;
            const uint8_t *restrict r2 = packed + (size_t)(m + 2) * (size_t)G + g0;
            const uint8_t *restrict r3 = packed + (size_t)(m + 3) * (size_t)G + g0;
            float a0 = y[m + 0];
            float a1 = y[m + 1];
            float a2 = y[m + 2];
            float a3 = y[m + 3];
            int tg = 0;
            for (; tg + 3 < tg_cnt; tg += 4) {
                const float *restrict l0 = lut_tile[tg + 0];
                const float *restrict l1 = lut_tile[tg + 1];
                const float *restrict l2 = lut_tile[tg + 2];
                const float *restrict l3 = lut_tile[tg + 3];
                a0 += (l0[r0[tg + 0]] + l1[r0[tg + 1]]) + (l2[r0[tg + 2]] + l3[r0[tg + 3]]);
                a1 += (l0[r1[tg + 0]] + l1[r1[tg + 1]]) + (l2[r1[tg + 2]] + l3[r1[tg + 3]]);
                a2 += (l0[r2[tg + 0]] + l1[r2[tg + 1]]) + (l2[r2[tg + 2]] + l3[r2[tg + 3]]);
                a3 += (l0[r3[tg + 0]] + l1[r3[tg + 1]]) + (l2[r3[tg + 2]] + l3[r3[tg + 3]]);
            }
            for (; tg < tg_cnt; ++tg) {
                const float *restrict lt = lut_tile[tg];
                a0 += lt[r0[tg]];
                a1 += lt[r1[tg]];
                a2 += lt[r2[tg]];
                a3 += lt[r3[tg]];
            }
            y[m + 0] = a0;
            y[m + 1] = a1;
            y[m + 2] = a2;
            y[m + 3] = a3;
        }
        for (; m < M; ++m) {
            const uint8_t *restrict rm = packed + (size_t)m * (size_t)G + g0;
            float acc = y[m];
            for (int tg = 0; tg < tg_cnt; ++tg) {
                acc += lut_tile[tg][rm[tg]];
            }
            y[m] = acc;
        }
    }

    for (int m = 0; m < M; ++m) {
        y[m] *= row_scale[m];
    }
}

/* -------------------------------------------------------------------------- */
/* 5. 4-Bit Spherical Codebook (2 weights/byte, 4.00 bpw)                     */
/* -------------------------------------------------------------------------- */

void hone_pack_q4_2(
    const uint8_t *restrict q_idx,
    uint8_t *restrict packed,
    int M,
    int K
) {
    if (!q_idx || !packed || M <= 0 || K <= 0) {
        return;
    }
    const int G = (K + 1) / 2;
    for (int m = 0; m < M; ++m) {
        const uint8_t *restrict qrow = q_idx + (size_t)m * (size_t)K;
        uint8_t *restrict prow = packed + (size_t)m * (size_t)G;
        for (int g = 0; g < G; ++g) {
            const int base = g * 2;
            uint8_t lo = (base + 0 < K) ? (qrow[base + 0] & 0x0Fu) : 0u;
            uint8_t hi = (base + 1 < K) ? (qrow[base + 1] & 0x0Fu) : 0u;
            prow[g] = (uint8_t)(lo | (hi << 4));
        }
    }
}

void hone_q4_2pack_matvec(
    const uint8_t *restrict packed,
    const float *restrict codebook16,
    const float *restrict row_scale,
    const float *restrict x,
    float *restrict y,
    int M,
    int K
) {
    if (!packed || !codebook16 || !row_scale || !x || !y || M <= 0 || K <= 0) {
        return;
    }
    const int G = (K + 1) / 2;
    for (int m = 0; m < M; ++m) {
        const uint8_t *restrict prow = packed + (size_t)m * (size_t)G;
        float acc = 0.0f;
        int g = 0;
        for (; g < K / 2; ++g) {
            uint8_t b = prow[g];
            acc += codebook16[b & 0x0Fu] * x[2 * g + 0]
                 + codebook16[(b >> 4) & 0x0Fu] * x[2 * g + 1];
        }
        if (K & 1) {
            uint8_t b = prow[g];
            acc += codebook16[b & 0x0Fu] * x[K - 1];
        }
        y[m] = acc * row_scale[m];
    }
}

/* -------------------------------------------------------------------------- */
/* 6. Hoist-Proof Repeated & Multi-Layer Bank Benchmark Helpers               */
/* -------------------------------------------------------------------------- */

static inline void hone_compiler_barrier(void *ptr) {
#if defined(__GNUC__) || defined(__clang__)
    __asm__ __volatile__("" : : "r"(ptr) : "memory");
#else
    volatile char *p = (volatile char *)ptr;
    (void)*p;
#endif
}

float hone_bench_fp32_iters(
    const float *restrict W,
    const float *restrict x,
    float *restrict y,
    int M,
    int K,
    int iters
) {
    float checksum = 0.0f;
    for (int i = 0; i < iters; ++i) {
        hone_fp32_matvec(W, x, y, M, K);
        hone_compiler_barrier(y);
        checksum += y[i % M];
    }
    return checksum;
}

float hone_bench_bf16_iters(
    const uint16_t *restrict W_bf16,
    const float *restrict x,
    float *restrict y,
    int M,
    int K,
    int iters
) {
    float checksum = 0.0f;
    for (int i = 0; i < iters; ++i) {
        hone_bf16_matvec(W_bf16, x, y, M, K);
        hone_compiler_barrier(y);
        checksum += y[i % M];
    }
    return checksum;
}

float hone_bench_ternary5_iters(
    const uint8_t *restrict packed,
    const float *restrict row_scale,
    const float *restrict x,
    float *restrict y,
    int M,
    int K,
    int iters
) {
    float checksum = 0.0f;
    for (int i = 0; i < iters; ++i) {
        hone_ternary_5pack_lut_matvec(packed, row_scale, x, y, M, K);
        hone_compiler_barrier(y);
        checksum += y[i % M];
    }
    return checksum;
}

float hone_bench_q2_iters(
    const uint8_t *restrict packed,
    const float *restrict codebook4,
    const float *restrict row_scale,
    const float *restrict x,
    float *restrict y,
    int M,
    int K,
    int iters
) {
    float checksum = 0.0f;
    for (int i = 0; i < iters; ++i) {
        hone_q2_4pack_lut_matvec(packed, codebook4, row_scale, x, y, M, K);
        hone_compiler_barrier(y);
        checksum += y[i % M];
    }
    return checksum;
}

float hone_bench_q4_iters(
    const uint8_t *restrict packed,
    const float *restrict codebook16,
    const float *restrict row_scale,
    const float *restrict x,
    float *restrict y,
    int M,
    int K,
    int iters
) {
    float checksum = 0.0f;
    for (int i = 0; i < iters; ++i) {
        hone_q4_2pack_matvec(packed, codebook16, row_scale, x, y, M, K);
        hone_compiler_barrier(y);
        checksum += y[i % M];
    }
    return checksum;
}

/* Multi-matrix bank sweeps simulating full-model decode across L distinct weight layers. */

float hone_bench_bank_fp32(
    const float *restrict W_bank,
    const float *restrict x,
    float *restrict y,
    int n_mats,
    int M,
    int K,
    int passes
) {
    const size_t stride = (size_t)M * (size_t)K;
    float checksum = 0.0f;
    for (int p = 0; p < passes; ++p) {
        for (int l = 0; l < n_mats; ++l) {
            hone_fp32_matvec(W_bank + (size_t)l * stride, x, y, M, K);
            hone_compiler_barrier(y);
            checksum += y[(p + l) % M];
        }
    }
    return checksum;
}

float hone_bench_bank_bf16(
    const uint16_t *restrict W_bank,
    const float *restrict x,
    float *restrict y,
    int n_mats,
    int M,
    int K,
    int passes
) {
    const size_t stride = (size_t)M * (size_t)K;
    float checksum = 0.0f;
    for (int p = 0; p < passes; ++p) {
        for (int l = 0; l < n_mats; ++l) {
            hone_bf16_matvec(W_bank + (size_t)l * stride, x, y, M, K);
            hone_compiler_barrier(y);
            checksum += y[(p + l) % M];
        }
    }
    return checksum;
}

float hone_bench_bank_ternary5(
    const uint8_t *restrict packed_bank,
    const float *restrict scale_bank,
    const float *restrict x,
    float *restrict y,
    int n_mats,
    int M,
    int K,
    int passes
) {
    const size_t p_stride = (size_t)M * (size_t)((K + 4) / 5);
    const size_t s_stride = (size_t)M;
    float checksum = 0.0f;
    for (int p = 0; p < passes; ++p) {
        for (int l = 0; l < n_mats; ++l) {
            hone_ternary_5pack_lut_matvec(
                packed_bank + (size_t)l * p_stride,
                scale_bank + (size_t)l * s_stride,
                x, y, M, K
            );
            hone_compiler_barrier(y);
            checksum += y[(p + l) % M];
        }
    }
    return checksum;
}

float hone_bench_bank_q2(
    const uint8_t *restrict packed_bank,
    const float *restrict codebook4,
    const float *restrict scale_bank,
    const float *restrict x,
    float *restrict y,
    int n_mats,
    int M,
    int K,
    int passes
) {
    const size_t p_stride = (size_t)M * (size_t)((K + 3) / 4);
    const size_t s_stride = (size_t)M;
    float checksum = 0.0f;
    for (int p = 0; p < passes; ++p) {
        for (int l = 0; l < n_mats; ++l) {
            hone_q2_4pack_lut_matvec(
                packed_bank + (size_t)l * p_stride,
                codebook4,
                scale_bank + (size_t)l * s_stride,
                x, y, M, K
            );
            hone_compiler_barrier(y);
            checksum += y[(p + l) % M];
        }
    }
    return checksum;
}
