/* C11 incremental Hone-X v3. No allocations or checkpoint expansion in the hot path. */
#include "honex.h"
#include <math.h>
#include <string.h>
#ifdef __AVX512F__
#include <immintrin.h>
#endif

static int u16(const uint8_t *p) {
    return p[0] + 256 * p[1];
}

/* Nearest positive gain with ties to even, as in the Python packer. */
static int gain(double x) {
    int a = (int)x;
    if (x - a > .5 || (x - a == .5 && (a & 1))) ++a;
    return a > 0 ? a : 1;
}

int hx_init(hx_model *model, const void *data, size_t bytes) {
    const uint8_t *p = data;
    if (!model || !p || bytes < 16 || u16(p+14)) return 0;
    int persistent = !memcmp(p, "HX04", 4);
    if (!persistent && memcmp(p, "HX03", 4)) return 0;
    int d = u16(p+4), w = u16(p+6), n = u16(p+8);
    if (!d || d > 4096 || d%24 || !w || w > 32768 || w%4 || n < 2 || n > 64) return 0;
    size_t trits = (size_t)d*d/12;
    size_t stride = d + trits + (size_t)d*w/2;
    uint64_t expected = 16 + 680*d + (uint64_t)n*stride;
    int up = u16(p+10), down = u16(p+12);
    if (expected != bytes || up != gain(4*sqrt(120.0/d)) ||
        down != gain(3*sqrt(920.0/(w*n)))) return 0;
    p += 16;
    if (memchr(p, 128, 424*d)) return 0;
    const uint8_t *layer = p + 424*d;
    for (int i = 0; i < n; ++i, layer += stride) {
        if (memchr(layer, 128, d)) return 0;
        for (size_t k = 0; k < trits; ++k) {
            unsigned q = layer[d+k];
            if (q & (q >> 1) & 0x55u) return 0;
        }
    }
    if (memchr(layer, 128, 256*d)) return 0;
    *model = (hx_model){p, d, w, n, up, down, persistent};
    return 1;
}

void hx_reset(hx_state *state) {
    memset(state, 0, sizeof *state);
}

size_t hx_scratch(const hx_model *m) {
    return (size_t)m->d + m->width;
}

static inline int8_t clip(int x) {
    return (int8_t)(x > 127 ? 127 : (x < -127 ? -127 : x));
}

/* floor(x / s + 1/2), including negative half ties. */
static inline int rounded(int x, int s) {
    return x >= 0 ? (x + s/2) / s : -((-x + s/2 - 1) / s);
}

static inline int sum8(const int8_t *x, int n) {
    int s = 0;
    for (int k = 0; k < n; ++k) s += x[k];
    return s;
}

/* Unsigned 2-bit dot. Subtract the input sum once for each row to re-centre.
 * Both trits and four-level projections use this primitive. */
static inline int dot2(const uint8_t *w, const int8_t *x, int n) {
    int i = 0, total = 0;
#ifdef __AVX512F__
    __m512i acc = _mm512_setzero_si512();
    /* The trailing 256*d byte readout always follows a packed matrix, so
     * an unaligned 16-byte load at the last packed group stays inside the
     * immutable payload. Zero the corresponding inactive input lanes. */
    for (; i < n; i += 64) {
        __m512i q = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(w + i/4)));
        unsigned lanes = n-i >= 64 ? 16u : (unsigned)(n-i)/4u;
        __m512i v = _mm512_maskz_loadu_epi32((__mmask16)((1u<<lanes)-1), x+i);
#ifdef __AVX512VNNI__
        q = _mm512_and_si512(_mm512_or_si512(q, _mm512_slli_epi32(q, 12)),
                             _mm512_set1_epi32(0x000f000f));
        q = _mm512_and_si512(_mm512_or_si512(q, _mm512_slli_epi32(q, 6)),
                             _mm512_set1_epi32(0x03030303));
        acc = _mm512_dpbusd_epi32(acc, q, v);
#else
        for (int k = 0; k < 4; ++k) {
            __m512i a = _mm512_and_si512(_mm512_srli_epi32(q, 2*k), _mm512_set1_epi32(3));
            __m512i b = _mm512_srai_epi32(_mm512_slli_epi32(v, 24 - 8*k), 24);
            acc = _mm512_add_epi32(acc, _mm512_mullo_epi32(a, b));
        }
#endif
    }
    total = _mm512_reduce_add_epi32(acc);
#endif
    for (; i < n; i += 4) {
        int q = w[i/4];
        total += (q&3)*x[i] + ((q>>2)&3)*x[i+1] + ((q>>4)&3)*x[i+2] + (q>>6)*x[i+3];
    }
    return total;
}

static void refine(int8_t *x, int d, const int8_t *bias, const uint8_t *r) {
    int m = d/3, stride = m/4;
    const uint8_t *a = r, *b = a + m*stride, *c = b + m*stride;
    for (int k = 0; k < m; ++k) x[k] = clip(x[k] + bias[k]);
    int s1 = sum8(x, m);
    for (int k = 0; k < m; ++k) {
        int v = dot2(a + k*stride, x, m) - s1;
        x[m+k] = clip(x[m+k] + bias[m+k] + rounded(v, 64));
    }
    int s2 = sum8(x+m, m);
    for (int k = 0; k < m; ++k) {
        int v = dot2(b + k*stride, x, m) - s1 + dot2(c + k*stride, x+m, m) - s2;
        x[2*m+k] = clip(x[2*m+k] + bias[2*m+k] + rounded(v, 64));
    }
}

/* Expand to the 28 gate positions. Each bit in the result marks one live row. */
static unsigned slots(const hx_state *s, int persistent, uint8_t val[28]) {
    unsigned live = hx_live(s);
    unsigned first = persistent ? (live & 31u) : s->extra;
    unsigned second = live;
    memcpy(val, s->recent, 7);
    memcpy(val + 7, s->first, 5);
    memcpy(val + 12, s->recent, 7);
    memcpy(val + 19, s->latest, 9);
    if (persistent) {
        val[18] = s->extra;
        second |= 1u << 6;
    }
    return (live & 127u) | (first << 7) | (second << 12);
}

void hx_step(const hx_model *m, hx_state *s, void *scratch, uint8_t token, float logits[256]) {
    int d = m->d, width = m->width;
    int8_t *x = scratch, *h = x + d;
    const int8_t *emb = (const int8_t *)m->payload, *gate = emb + 256*d;
    const uint8_t *p = m->payload + 424*d;
    uint8_t val[28];
    hx_advance(s, token, m->persistent);
    unsigned live = slots(s, m->persistent, val);
    memset(x, 0, d);
    for (int i = 0; i < m->depth; ++i) {
        if (i < 2) {
            int mix[4096];
            memset(mix, 0, d * sizeof *mix);
            for (int j = i ? 12 : 0; j < (i ? 28 : 12); ++j) {
                if (!(live & (1u << j))) continue;
                int v = val[j];
                int wire = (v & 32) ? (v >> (2-i)) % 5 : 5;
                const int8_t *e = emb + v*d, *g = gate + (j*6 + wire)*d;
                for (int k = 0; k < d; ++k) mix[k] += e[k]*g[k];
            }
            for (int k = 0; k < d; ++k) x[k] = clip(x[k] + rounded(mix[k], 128));
        }
        const int8_t *bias = (const int8_t *)p;
        const uint8_t *r = p + d;
        p = r + d*d/12;
        int offset = 3*sum8(x, d);
        for (int k = 0; k < width; ++k, p += d/4) {
            int v = (2*dot2(p, x, d) - offset) * m->up;
            h[k] = v < 0 ? 0 : clip(rounded(v, 128));
        }
        offset = 3*sum8(h, width);
        for (int k = 0; k < d; ++k, p += width/4) {
            int v = (2*dot2(p, h, width) - offset) * m->down;
            x[k] = clip(x[k] + rounded(v, 128));
        }
        refine(x, d, bias, r);
    }
    for (int i = 0; i < 256; ++i, p += d) {
        int dot = 0;
        const int8_t *row = (const int8_t *)p;
        for (int k = 0; k < d; ++k) dot += x[k]*row[k];
        logits[i] = (float)dot / 4096.f;
    }
}
