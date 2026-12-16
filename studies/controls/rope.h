/* INT8 incremental RoPE decoder, weight, activation and KV quantisation.
 * Compile -std=c11 -O3 -march=native -ffp-contract=off -lm.
 * Load immutable rp_model once before sharing it across independent streams.
 * Caller supplies aligned heap memory and 0 <= pos < length <= 4096.
 * Every stream begins at pos=0, which logically resets its KV cache.
 */
#ifndef HONE_INT8_ROPE_H
#define HONE_INT8_ROPE_H
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <math.h>
#include <float.h>

enum { RP_D = 64, RP_H = 16, RP_FF = 258,
       RP_BYTES = 71424 + 264 * RP_FF };

#define RP_MATRIX(name, n, m) uint8_t name[(n)*(m)]; float name##_s[m]
typedef struct {
    float norm1[RP_D];
    RP_MATRIX(qkv, RP_D, 3 * RP_D);
    RP_MATRIX(proj, RP_D, RP_D);
    float norm2[RP_D];
    RP_MATRIX(up, RP_D, RP_FF);
    RP_MATRIX(down, RP_FF, RP_D);
} rp_block;
typedef struct {
    int8_t emb[256][RP_D];
    float emb_s[256];
    rp_block layers[2];
    float norm[RP_D];
    RP_MATRIX(out, RP_D, 256);
} rp_weights;
#undef RP_MATRIX
static rp_weights rp_model;

static inline int rp_valid(const float *a, int n, int scale) {
    for (int i = 0; i < n; ++i) {
        if (!isfinite(a[i])) return 0;
        if (scale ? (a[i] <= 0 || a[i] > 1) : fabsf(a[i]) > 32) return 0;
    }
    return 1;
}

static inline int rope_init(const unsigned char *buf, size_t len) {
    uint16_t endian = 1;
    if (!buf || len != RP_BYTES || sizeof(rp_model) != len ||
        *(const unsigned char *)&endian != 1 ||
        sizeof(float) != 4 || FLT_MANT_DIG != 24 || FLT_RADIX != 2) return 0;
    memcpy(&rp_model, buf, len);
    if (!rp_valid(rp_model.emb_s, 256, 1) ||
        !rp_valid(rp_model.norm, RP_D, 0) ||
        !rp_valid(rp_model.out_s, 256, 1)) return 0;
    for (int i = 0; i < 2; ++i) {
        const rp_block *b = &rp_model.layers[i];
        if (!rp_valid(b->norm1, RP_D, 0) || !rp_valid(b->norm2, RP_D, 0) ||
            !rp_valid(b->qkv_s, 3 * RP_D, 1) || !rp_valid(b->proj_s, RP_D, 1) ||
            !rp_valid(b->up_s, RP_FF, 1) || !rp_valid(b->down_s, RP_D, 1)) return 0;
    }
    return 1;
}

static inline size_t rope_state(int length) {
    /* 2 layers of KV, four cache scales, temporary scores and coefficients */
    return (4 * RP_D + 4 * sizeof(float) + sizeof(float) + 1) * (size_t)length;
}

static inline float rp_quant(const float *restrict x, int8_t *restrict q, int n) {
    float peak = 0;
    for (int i = 0; i < n; ++i)
        if (fabsf(x[i]) > peak) peak = fabsf(x[i]);
    float s = peak > 1e-30f ? peak / 127.0f : 1.0f;
    float inv = 1.0f / s;
    for (int i = 0; i < n; ++i) q[i] = (int8_t)nearbyintf(x[i] * inv);
    return s;
}

static inline int32_t rp_bias(const int8_t *q, int n) {
    int32_t sum = 0;
    for (int i = 0; i < n; ++i) sum += q[i];
    return -128 * sum;
}

static inline int32_t rp_dot(const uint8_t *restrict a, const int8_t *restrict b, int n) {
    int32_t sum = 0;
    for (int i = 0; i < n; ++i) sum += (int32_t)a[i] * b[i];
    return sum;
}

static inline void rp_linear(const float *x, const uint8_t *w, const float *ws,
                             float *restrict y, int n, int m) {
    int8_t q[RP_FF];
    float s = rp_quant(x, q, n);
    /* Stored rows have zero point 128. Compute its correction once per input. */
    int32_t bias = rp_bias(q, n);
    for (int j = 0; j < m; ++j)
        y[j] = (float)(rp_dot(w + j*n, q, n) + bias) * (s * ws[j]);
}

static inline void rp_rms(const float *x, const float *gain, float *y) {
    float sq = 0;
    for (int i = 0; i < RP_D; ++i) sq += x[i] * x[i];
    float factor = 1.0f / sqrtf(sq / RP_D + 1e-5f);
    for (int i = 0; i < RP_D; ++i) y[i] = x[i] * factor * gain[i];
}

static inline void rp_rot(float *x, float c, float s) {
    float a = x[0], b = x[1];
    x[0] = a * c - b * s;
    x[1] = a * s + b * c;
}

static inline void rp_attend(uint8_t *restrict keys, int length, int pos,
                             const float *ks, const float *vs, float qs,
                             uint8_t *restrict coeff, const int8_t *q,
                             const int8_t *k, const int8_t *v,
                             float *restrict scores, float *restrict out) {
    /* K[position,channel] and V[channel,position] keep both dot products contiguous. */
    int8_t *values = (int8_t *)(keys + RP_H * length);
    for (int i = 0; i < RP_H; ++i) {
        keys[pos * RP_H + i] = (uint8_t)(k[i] + 128);
        values[i * length + pos] = v[i];
    }
    int32_t bias = rp_bias(q, RP_H);
    for (int j = 0; j <= pos; ++j)
        scores[j] = (float)(rp_dot(keys + j * RP_H, q, RP_H) + bias) * (qs * ks[j]);
    float max = scores[0];
    for (int j = 1; j <= pos; ++j)
        if (scores[j] > max) max = scores[j];
    float total = 0, peak = 0;
    for (int j = 0; j <= pos; ++j) {
        scores[j] = expf((scores[j] - max) * (1.0f / sqrtf(RP_H)));
        total += scores[j];
        scores[j] *= vs[j];
        if (scores[j] > peak) peak = scores[j];
    }
    float s = peak > 1e-30f ? peak / 127.0f : 1.0f;
    float inv = 1.0f / s;
    for (int j = 0; j <= pos; ++j)
        coeff[j] = (uint8_t)nearbyintf(scores[j] * inv);
    for (int i = 0; i < RP_H; ++i)
        out[i] = (float)rp_dot(coeff, values + i * length, pos + 1) * s / total;
}

static inline void rope_step(int id, int pos, int length, void *state, float *logits) {
    const rp_weights *m = &rp_model;
    float *scales = state;
    float *scores = scales + 4 * length;
    uint8_t *kv = (uint8_t *)(scores + length);
    uint8_t *coeff = kv + 4 * RP_D * length;
    float cosines[RP_H / 2], sines[RP_H / 2];
    for (int i = 0; i < RP_H / 2; ++i) {
        float phase = pos * (1.0f / (float)pow(10000., (double)(2 * i) / RP_H));
        cosines[i] = cosf(phase);
        sines[i] = sinf(phase);
    }
    float x[RP_D], norm[RP_D], qkv[3 * RP_D], context[RP_D], delta[RP_D], hidden[RP_FF];
    for (int i = 0; i < RP_D; ++i) x[i] = m->emb[id][i] * m->emb_s[id];
    for (int l = 0; l < 2; ++l) {
        const rp_block *b = &m->layers[l];
        rp_rms(x, b->norm1, norm);
        rp_linear(norm, b->qkv, b->qkv_s, qkv, RP_D, 3 * RP_D);
        for (int h = 0; h < 4; ++h) {
            float *q = qkv + h * RP_H, *k = q + RP_D;
            for (int i = 0; i < RP_H / 2; ++i) {
                rp_rot(q + 2 * i, cosines[i], sines[i]);
                rp_rot(k + 2 * i, cosines[i], sines[i]);
            }
        }
        int8_t quantized[3 * RP_D];
        float *ks = scales + 2 * l * length, *vs = ks + length;
        float qs = rp_quant(qkv, quantized, RP_D);
        ks[pos] = rp_quant(qkv + RP_D, quantized + RP_D, RP_D);
        vs[pos] = rp_quant(qkv + 2 * RP_D, quantized + 2 * RP_D, RP_D);
        for (int h = 0; h < 4; ++h) {
            const int8_t *q = quantized + h * RP_H;
            rp_attend(kv + (l * 4 + h) * 2 * RP_H * length, length, pos, ks, vs,
                      qs, coeff, q, q + RP_D, q + 2 * RP_D, scores, context + h * RP_H);
        }
        rp_linear(context, b->proj, b->proj_s, delta, RP_D, RP_D);
        for (int i = 0; i < RP_D; ++i) x[i] += delta[i];
        rp_rms(x, b->norm2, norm);
        rp_linear(norm, b->up, b->up_s, hidden, RP_D, RP_FF);
        for (int i = 0; i < RP_FF; ++i) {
            float a = hidden[i];
            hidden[i] = 0.5f * a * (1.0f + erff(a * 0.7071067811865475f));
        }
        rp_linear(hidden, b->down, b->down_s, delta, RP_FF, RP_D);
        for (int i = 0; i < RP_D; ++i) x[i] += delta[i];
    }
    rp_rms(x, m->norm, norm);
    rp_linear(norm, m->out, m->out_s, logits, RP_D, 256);
}
#endif
