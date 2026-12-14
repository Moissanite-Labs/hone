/*
 * sixhundred_cell_c11.h
 * Standalone C11 AVX-512 VBMI + VNNI Kernel for Hone-0 v2 600-Cell+8 (1 B / 4D = 2.0000 bpw, 1 KiB L1 LUT)
 *
 * Codebook geometry:
 *   - 120 vertices of the regular 600-cell (2I subset SU(2) ~= S^3), achieving exact
 *     Coxeter-Few-Rogers 3-sphere simplex covering saturation (minimax cos^2 = (7 + 3*sqrt(5))/16)
 *   - + 8 antipodal deep-hole vertices of the dual 120-cell -> 128 unit directions (7 bits)
 *   - + 1-bit Chi(4) two-level radial gain {1.356056, 2.430043} -> 256 states in R^4 (1 byte / 4 weights)
 *   - Canonical int8 / biased-uint8 codebook occupies 256 * 4 B = 1,024 B (1.000 KiB = 16 ZMM registers).
 */

#ifndef SIXHUNDRED_CELL_C11_H
#define SIXHUNDRED_CELL_C11_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    SHC_FMT_600CELL_2BPW = 1, /* 1 B / 4D = 2.0000 bpw + 1 FP32 scale/row (0 tail waste on K % 4 == 0) */
    SHC_FMT_TERNARY_5TRIT = 2,/* 1 B / 5w = 1.6000 bpw + 1 FP32 scale/row ((K+4)/5 B/row) */
    SHC_FMT_Q2_K          = 3 /* 84 B / 256w GGML Q2_K super-block baseline */
};

typedef struct {
    uint8_t  scales[16];
    uint8_t  qs[64];
    uint16_t d;
    uint16_t dmin;
} shc_block_q2_K;

_Static_assert(sizeof(shc_block_q2_K) == 84, "shc_block_q2_K must be 84 bytes");

typedef struct {
    float   d;
    int8_t  qs[256];
    int16_t bsums[16];
} shc_block_q8_K;

_Static_assert(sizeof(shc_block_q8_K) == 292, "shc_block_q8_K must be 292 bytes");

typedef struct {
    int            rows;
    int            cols;
    int            fmt;
    size_t         packed_row_bytes;
    const uint8_t *packed;
    const float   *row_scales; /* [rows] for 600-cell+8 and ternary-5trit; NULL for Q2_K */
} shc_layer_desc;

int           shc_init(void);
int           shc_has_avx512_vbmi_vnni(void);
const int8_t *shc_get_lut_i8(void);       /* [256 * 4] = 1,024 B signed int8 codebook (thread-safe lazy init; NULL on error) */
const float  *shc_get_codebook_f32(void); /* [256 * 4] unquantized float32 reference codebook (thread-safe lazy init; NULL on error) */

/* Quantize float32 activation vector x[0..cols-1] to symmetric int8 + float32 scale (0-ULP portable) */
int shc_quantize_act_i8(const float *x, int cols, int8_t *out_q, float *out_scale);
int shc_quantize_act_q8k(const float *x, int cols, shc_block_q8_K *out_q8);

/* Encoders & Dequantizers */
int shc_encode_600cell(const float *W, int rows, int cols, uint8_t *out_packed, float *out_row_scales);
int shc_dequantize_600cell(const uint8_t *packed, const float *row_scales, int rows, int cols, float *out_W);

int shc_encode_ternary_5trit(const float *W, int rows, int cols, uint8_t *out_packed, float *out_row_scales);
int shc_dequantize_ternary_5trit(const uint8_t *packed, const float *row_scales, int rows, int cols, float *out_W); /* rejects packed codes >= 243 */

int shc_encode_q2k(const float *W, int rows, int cols, shc_block_q2_K *out_blocks);
int shc_dequantize_q2k(const shc_block_q2_K *blocks, int rows, int cols, float *out_W);

/* Single-thread & Multi-thread (1T / 4T / 8T) GEMV execution (use_simd: 0 = scalar, 1 = AVX-512) */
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
);

int shc_gemv_ternary_5trit_f32(
    const uint8_t *packed,
    const float   *row_scales,
    const float   *x,
    float         *y,
    int            rows,
    int            cols,
    int            n_threads
);

int shc_gemv_q2k_q8k(
    const shc_block_q2_K *W_blocks,
    const shc_block_q8_K *x_q8,
    float                *y,
    int                   rows,
    int                   cols,
    int                   n_threads,
    int                   use_simd
);

/*
 * Multi-layer persistent-thread-pool synthetic projection sweep helper across a layer inventory.
 * Validates layer descriptors (including packed ternary bytes < 243) before timing and returns
 * median microseconds across `trials` passes (after `warmup` passes), or < 0.0 on error.
 */
double shc_bench_layer_suite_us(
    const shc_layer_desc *layers,
    int                   n_layers,
    const float          *x_in,
    float                *y_scratch,
    int                   n_threads,
    int                   use_simd,
    int                   warmup,
    int                   trials
);

#ifdef __cplusplus
}
#endif

#endif /* SIXHUNDRED_CELL_C11_H */
