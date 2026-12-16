#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

static inline void e8p_decode_impl(unsigned word, const int8_t *table, int8_t *q4)
{
    unsigned s = word & 127, last = __builtin_parity(s);
    int shift = (word & 128) ? -1 : 1;
    for (unsigned j = 0; j < 8; j++) {
        int t = table[8 * (word >> 8) + j];
        unsigned neg = j == 7 ? last : ((s >> j) & 1);
        q4[j] = 2 * (neg ? -t : t) + shift;
    }
}

void e8p_decode(unsigned word, const int8_t *table, int8_t *q4)
{
    e8p_decode_impl(word, table, q4);
}

static inline unsigned e8p_load16le(const uint8_t *p)
{
    return (unsigned)p[0] | ((unsigned)p[1] << 8);
}

static inline unsigned e8p_load24le(const uint8_t *p)
{
    return (unsigned)p[0] | ((unsigned)p[1] << 8) | ((unsigned)p[2] << 16);
}

static inline unsigned e8p_word_at(const uint8_t *row, size_t group, unsigned bits)
{
    if (bits == 16)
        return e8p_load16le(row + 2 * group);
    const uint8_t *p = row + 3 * (group >> 1);
    const unsigned pair = e8p_load24le(p);
    return (group & 1) ? (pair >> 12) : (pair & 4095u);
}

#if defined(__AVX2__)
static inline void e8p_load4_words(const uint8_t *row, size_t group, unsigned bits,
                                   unsigned *w0, unsigned *w1, unsigned *w2, unsigned *w3)
{
    if (bits == 16) {
        const uint8_t *p = row + 2 * group;
        *w0 = e8p_load16le(p);
        *w1 = e8p_load16le(p + 2);
        *w2 = e8p_load16le(p + 4);
        *w3 = e8p_load16le(p + 6);
    } else {
        const uint8_t *p = row + 3 * (group >> 1);
        const unsigned a = e8p_load24le(p);
        const unsigned b = e8p_load24le(p + 3);
        *w0 = a & 4095u;
        *w1 = a >> 12;
        *w2 = b & 4095u;
        *w3 = b >> 12;
    }
}
#endif

static inline int32_t e8p_tail_group(unsigned word, const int8_t *table, const int8_t *x)
{
    const unsigned s = word & 127u;
    const unsigned last = (unsigned)__builtin_parity(s);
    const int shift = (word & 128u) ? -1 : 1;
    int32_t acc = 0;
    for (unsigned j = 0; j < 8; j++) {
        const int t = table[8 * (word >> 8) + j];
        const unsigned neg = j == 7 ? last : ((s >> j) & 1u);
        const int q4 = 2 * (neg ? -t : t) + shift;
        acc += (int32_t)(q4 + 16) * (int32_t)x[j];
    }
    return acc;
}

#if defined(__AVX2__)
static inline uint64_t e8p_load64(const void *p)
{
    uint64_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline uint64_t e8p_splat_byte(unsigned v)
{
    return (uint64_t)(uint8_t)v * UINT64_C(0x0101010101010101);
}

static inline int32_t e8p_hsum256_epi32(__m256i v)
{
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4e));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xb1));
    return _mm_cvtsi128_si32(s);
}

static inline uint64_t e8p_wire_splat(unsigned word)
{
    const unsigned s = word & 127u;
    const uint64_t splat = e8p_splat_byte(word & 255u);
    const uint64_t parity = (uint64_t)__builtin_parity(s) << 56;
    return (splat & ~UINT64_C(0x0100000000000000)) | parity;
}

static inline __m256i e8p_decode4_avx2(unsigned w0, unsigned w1, unsigned w2, unsigned w3,
                                       const int8_t *table)
{
    const uint64_t signs0 = e8p_wire_splat(w0);
    const uint64_t signs1 = e8p_wire_splat(w1);
    const uint64_t signs2 = e8p_wire_splat(w2);
    const uint64_t signs3 = e8p_wire_splat(w3);
    const uint64_t row0 = e8p_load64(table + 8 * (w0 >> 8));
    const uint64_t row1 = e8p_load64(table + 8 * (w1 >> 8));
    const uint64_t row2 = e8p_load64(table + 8 * (w2 >> 8));
    const uint64_t row3 = e8p_load64(table + 8 * (w3 >> 8));

    const __m256i bitplane = _mm256_set_epi64x(
        (long long)UINT64_C(0x0140201008040201), (long long)UINT64_C(0x0140201008040201),
        (long long)UINT64_C(0x0140201008040201), (long long)UINT64_C(0x0140201008040201));
    const __m256i highbit = _mm256_set1_epi8(-128);
    const __m256i one = _mm256_set1_epi8(1);
    const __m256i wire = _mm256_set_epi64x((long long)signs3, (long long)signs2,
                                           (long long)signs1, (long long)signs0);
    const __m256i rows = _mm256_set_epi64x((long long)row3, (long long)row2,
                                           (long long)row1, (long long)row0);
    const __m256i setbits = _mm256_and_si256(wire, bitplane);
    const __m256i negmask = _mm256_cmpeq_epi8(setbits, bitplane);
    const __m256i shiftset = _mm256_and_si256(wire, highbit);
    const __m256i shiftmask = _mm256_cmpeq_epi8(shiftset, highbit);
    const __m256i shifts = _mm256_or_si256(shiftmask, one);
    const __m256i signed_rows = _mm256_sub_epi8(_mm256_xor_si256(rows, negmask), negmask);
    const __m256i doubled = _mm256_add_epi8(signed_rows, signed_rows);
    const __m256i q4 = _mm256_add_epi8(doubled, shifts);
    return _mm256_add_epi8(q4, _mm256_set1_epi8(16));
}
#endif

static int32_t e8p_sum_x(const int8_t *x, size_t cols)
{
    int32_t sum = 0;
    size_t i = 0;
#if defined(__AVX2__)
    const __m256i ones8 = _mm256_set1_epi8(1);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256i vacc = _mm256_setzero_si256();
    for (; i + 32 <= cols; i += 32) {
        const __m256i xv = _mm256_loadu_si256((const __m256i *)(x + i));
        const __m256i pairs = _mm256_maddubs_epi16(ones8, xv);
        vacc = _mm256_add_epi32(vacc, _mm256_madd_epi16(pairs, ones16));
    }
    sum = e8p_hsum256_epi32(vacc);
#endif
    for (; i < cols; i++)
        sum += x[i];
    return sum;
}

#if !defined(__AVX2__)
static int32_t e8p_dot_row_scalar(const uint8_t *row, const int8_t *table,
                                  const int8_t *x, size_t cols, unsigned bits)
{
    const size_t groups = cols / 8;
    int32_t acc = 0;
    for (size_t g = 0; g < groups; g++) {
        const unsigned word = e8p_word_at(row, g, bits);
        acc += e8p_tail_group(word, table, x + 8 * g);
    }
    return acc;
}
#endif

#if defined(__AVX2__)
static int32_t e8p_dot_row_avx2(const uint8_t *row, const int8_t *table,
                                const int8_t *x, size_t cols, unsigned bits)
{
    const size_t groups = cols / 8;
#if !(defined(__AVX512VNNI__) && defined(__AVX512VL__)) && !defined(__AVXVNNI__)
    const __m256i ones16 = _mm256_set1_epi16(1);
#endif
    __m256i vacc = _mm256_setzero_si256();
    size_t g = 0;
    for (; g + 4 <= groups; g += 4) {
        unsigned w0, w1, w2, w3;
        e8p_load4_words(row, g, bits, &w0, &w1, &w2, &w3);
        const __m256i weights = e8p_decode4_avx2(w0, w1, w2, w3, table);
        const __m256i xv = _mm256_loadu_si256((const __m256i *)(x + 8 * g));
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
        vacc = _mm256_dpbusd_epi32(vacc, weights, xv);
#elif defined(__AVXVNNI__)
        vacc = _mm256_dpbusd_avx_epi32(vacc, weights, xv);
#else
        const __m256i pairs = _mm256_maddubs_epi16(weights, xv);
        vacc = _mm256_add_epi32(vacc, _mm256_madd_epi16(pairs, ones16));
#endif
    }
    int32_t acc = e8p_hsum256_epi32(vacc);
    for (; g < groups; g++) {
        const unsigned word = e8p_word_at(row, g, bits);
        acc += e8p_tail_group(word, table, x + 8 * g);
    }
    return acc;
}
#endif

static inline int32_t e8p_dot_row(const uint8_t *row, const int8_t *table,
                                  const int8_t *x, size_t cols, unsigned bits)
{
#if defined(__AVX2__)
    return e8p_dot_row_avx2(row, table, x, cols, bits);
#else
    return e8p_dot_row_scalar(row, table, x, cols, bits);
#endif
}

int e8p_gemv(const uint8_t *packed, const int8_t *table, const int8_t *x,
             const float *scales, float xscale, float *out,
             size_t rows, size_t cols, unsigned bits)
{
    if (packed == NULL || table == NULL || x == NULL || scales == NULL || out == NULL)
        return 0;
    if (rows == 0 || cols == 0 || cols > 65536)
        return 0;
    if (bits == 12) {
        if (cols % 16 != 0)
            return 0;
    } else if (bits == 16) {
        if (cols % 8 != 0)
            return 0;
    } else {
        return 0;
    }

    const size_t rowbytes = bits == 12 ? 3 * (cols / 16) : cols / 4;
    if (rows > SIZE_MAX / rowbytes || rows > SIZE_MAX / sizeof(float))
        return 0;

    const int32_t sum_x = e8p_sum_x(x, cols);
    for (size_t r = 0; r < rows; r++) {
        const uint8_t *row = packed + r * rowbytes;
        const int32_t biased = e8p_dot_row(row, table, x, cols, bits);
        const int32_t dot = biased - 16 * sum_x;
        out[r] = (float)dot * (0.25f * scales[r]) * xscale;
    }
    return 1;
}

#ifdef E8P_TEST_MAIN
#include <stdio.h>
#include <stdlib.h>

#define E8P_CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "e8p selftest failure %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        exit(1); \
    } \
} while (0)

static void test_ref_decode(unsigned word, const int8_t *table, int8_t *q4)
{
    const unsigned s = word & 127u;
    unsigned last = 0;
    for (unsigned j = 0; j < 7; j++)
        last ^= (s >> j) & 1u;
    const int shift = (word & 128u) ? -1 : 1;
    for (unsigned j = 0; j < 8; j++) {
        const int t = table[8 * (word >> 8) + j];
        const unsigned neg = j == 7 ? last : ((s >> j) & 1u);
        q4[j] = (int8_t)(2 * (neg ? -t : t) + shift);
    }
}

static void make_test_table(size_t rows, int8_t *table)
{
    int positive_last = 0, negative_last = 0;
    for (size_t r = 0; r < rows; r++) {
        int sum = 0;
        for (size_t j = 0; j < 7; j++) {
            const int mag = 1 + 2 * (int)((r * 5 + j * 3 + 1) % 3);
            const int sign = ((r >> (j % 8)) ^ (r + j)) & 1 ? -1 : 1;
            const int v = sign * mag;
            table[8 * r + j] = (int8_t)v;
            sum += v;
        }
        const int preferred = r & 1 ? -1 : 1;
        int chosen = 0;
        for (int magi = 0; magi < 3 && !chosen; magi++) {
            const int mag = 1 + 2 * ((int)(r + magi) % 3);
            for (int si = 0; si < 2 && !chosen; si++) {
                const int sign = si == 0 ? preferred : -preferred;
                const int v = sign * mag;
                if ((sum + v) % 4 == 0)
                    chosen = v;
            }
        }
        E8P_CHECK(chosen != 0);
        table[8 * r + 7] = (int8_t)chosen;
        if (chosen > 0)
            positive_last = 1;
        else
            negative_last = 1;
        sum += chosen;
        E8P_CHECK(sum % 4 == 0);
        for (size_t j = 0; j < 8; j++) {
            const int v = table[8 * r + j];
            E8P_CHECK(v >= -5 && v <= 5 && v != 0 && (v & 1) != 0);
        }
    }
    E8P_CHECK(positive_last && negative_last);
}

static unsigned test_word_value(size_t row, size_t group, unsigned bits)
{
    const unsigned mask = bits == 12 ? 4095u : 65535u;
    const size_t pair = group >> 1;
    if ((pair & 7u) == 0)
        return (group & 1) ? 0u : mask;
    if ((pair & 7u) == 1)
        return (group & 1) ? mask : 0u;
    if ((pair & 7u) == 2)
        return (group & 1) ? (mask ^ 0x55u) : 0x80u;
    if ((pair & 7u) == 3)
        return (group & 1) ? 0x7fu : (mask ^ 0x80u);
    uint32_t z = (uint32_t)(row * UINT32_C(0x9e3779b9) + group * UINT32_C(0x85ebca6b) + bits);
    z ^= z >> 16;
    z *= UINT32_C(0x7feb352d);
    z ^= z >> 15;
    return z & mask;
}

static size_t test_rowbytes(size_t cols, unsigned bits)
{
    return bits == 12 ? 3 * (cols / 16) : cols / 4;
}

static void test_pack_row(uint8_t *packed, size_t row, size_t cols, unsigned bits)
{
    const size_t rowbytes = test_rowbytes(cols, bits);
    uint8_t *out = packed + row * rowbytes;
    const size_t groups = cols / 8;
    if (bits == 16) {
        for (size_t g = 0; g < groups; g++) {
            const unsigned w = test_word_value(row, g, bits);
            out[2 * g] = (uint8_t)w;
            out[2 * g + 1] = (uint8_t)(w >> 8);
        }
    } else {
        for (size_t g = 0; g < groups; g += 2) {
            const unsigned w0 = test_word_value(row, g, bits);
            const unsigned w1 = test_word_value(row, g + 1, bits);
            uint8_t *p = out + 3 * (g >> 1);
            p[0] = (uint8_t)w0;
            p[1] = (uint8_t)((w0 >> 8) | (w1 << 4));
            p[2] = (uint8_t)(w1 >> 4);
        }
    }
}

static int32_t test_ref_dot_row(const uint8_t *row, const int8_t *table,
                                const int8_t *x, size_t cols, unsigned bits)
{
    const size_t groups = cols / 8;
    int32_t acc = 0;
    for (size_t g = 0; g < groups; g++) {
        unsigned word;
        if (bits == 16) {
            word = (unsigned)row[2 * g] | ((unsigned)row[2 * g + 1] << 8);
        } else {
            const uint8_t *p = row + 3 * (g >> 1);
            const unsigned pair = (unsigned)p[0] | ((unsigned)p[1] << 8) | ((unsigned)p[2] << 16);
            word = (g & 1) ? (pair >> 12) : (pair & 4095u);
        }
        int8_t q4[8];
        test_ref_decode(word, table, q4);
        for (size_t j = 0; j < 8; j++)
            acc += (int32_t)q4[j] * (int32_t)x[8 * g + j];
    }
    return acc;
}

static void test_decode_all(const int8_t *table, unsigned bits)
{
    const unsigned words = 1u << bits;
    int8_t got[8], want[8];
    for (unsigned word = 0; word < words; word++) {
        e8p_decode(word, table, got);
        test_ref_decode(word, table, want);
        E8P_CHECK(memcmp(got, want, 8) == 0);
    }
}

static void fill_test_x(int8_t *x, size_t cols, int all_extreme)
{
    for (size_t i = 0; i < cols; i++) {
        if (all_extreme) {
            x[i] = (i & 1) ? 127 : -128;
        } else if (i % 11 == 0) {
            x[i] = -128;
        } else if (i % 7 == 0) {
            x[i] = 127;
        } else {
            uint32_t z = (uint32_t)(i * UINT32_C(2654435761) + cols);
            z ^= z >> 13;
            z *= UINT32_C(2246822519);
            x[i] = (int8_t)((int)(z % 256) - 128);
        }
    }
}

static void test_gemv_case(const int8_t *table, unsigned bits, size_t rows, size_t cols,
                           float xscale, int all_extreme)
{
    const size_t rowbytes = test_rowbytes(cols, bits);
    uint8_t *packed = malloc(rows * rowbytes);
    int8_t *x = malloc(cols);
    float *scales = malloc(rows * sizeof(float));
    float *got = malloc(rows * sizeof(float));
    float *want = malloc(rows * sizeof(float));
    E8P_CHECK(packed != NULL && x != NULL && scales != NULL && got != NULL && want != NULL);
    for (size_t r = 0; r < rows; r++)
        test_pack_row(packed, r, cols, bits);
    fill_test_x(x, cols, all_extreme);
    for (size_t r = 0; r < rows; r++)
        scales[r] = 0.125f + 0.03125f * (float)((r * 5 + cols) % 13);
    memset(got, 0xa5, rows * sizeof(float));
    E8P_CHECK(e8p_gemv(packed, table, x, scales, xscale, got, rows, cols, bits) == 1);
    for (size_t r = 0; r < rows; r++) {
        const int32_t dot = test_ref_dot_row(packed + r * rowbytes, table, x, cols, bits);
        want[r] = (float)dot * (0.25f * scales[r]) * xscale;
        E8P_CHECK(got[r] == want[r]);
    }
    free(packed);
    free(x);
    free(scales);
    free(got);
    free(want);
}


static void test_gemv_exhaustive_words(const int8_t *table, unsigned bits)
{
    const unsigned words = 1u << bits;
    const size_t groups_per_row = bits == 12 ? words : 8192;
    const size_t rows = words / groups_per_row;
    const size_t cols = groups_per_row * 8;
    const size_t rowbytes = test_rowbytes(cols, bits);
    uint8_t *packed = malloc(rows * rowbytes);
    int8_t *x = malloc(cols);
    float *scales = malloc(rows * sizeof(float));
    float *got = malloc(rows * sizeof(float));
    E8P_CHECK(packed != NULL && x != NULL && scales != NULL && got != NULL);
    for (size_t r = 0; r < rows; r++) {
        uint8_t *outrow = packed + r * rowbytes;
        for (size_t g = 0; g < groups_per_row; g++) {
            const unsigned word = (unsigned)(r * groups_per_row + g);
            if (bits == 16) {
                outrow[2 * g] = (uint8_t)word;
                outrow[2 * g + 1] = (uint8_t)(word >> 8);
            } else {
                uint8_t *q = outrow + 3 * (g >> 1);
                if ((g & 1) == 0) {
                    q[0] = (uint8_t)word;
                    q[1] = (uint8_t)(word >> 8);
                } else {
                    q[1] = (uint8_t)((q[1] & 0x0fu) | (word << 4));
                    q[2] = (uint8_t)(word >> 4);
                }
            }
        }
        scales[r] = 0.25f + 0.0625f * (float)r;
    }
    fill_test_x(x, cols, 0);
    E8P_CHECK(e8p_gemv(packed, table, x, scales, 0.5f, got, rows, cols, bits) == 1);
    for (size_t r = 0; r < rows; r++) {
        const int32_t dot = test_ref_dot_row(packed + r * rowbytes, table, x, cols, bits);
        const float want = (float)dot * (0.25f * scales[r]) * 0.5f;
        E8P_CHECK(got[r] == want);
    }
    free(packed);
    free(x);
    free(scales);
    free(got);
}

static void test_invalid(const int8_t *table)
{
    uint8_t packed[64] = {0};
    int8_t x[16] = {0};
    float scales[2] = {1.0f, 1.0f};
    float out[2] = {0.0f, 0.0f};
    E8P_CHECK(e8p_gemv(NULL, table, x, scales, 1.0f, out, 1, 16, 12) == 0);
    E8P_CHECK(e8p_gemv(packed, NULL, x, scales, 1.0f, out, 1, 16, 12) == 0);
    E8P_CHECK(e8p_gemv(packed, table, NULL, scales, 1.0f, out, 1, 16, 12) == 0);
    E8P_CHECK(e8p_gemv(packed, table, x, NULL, 1.0f, out, 1, 16, 12) == 0);
    E8P_CHECK(e8p_gemv(packed, table, x, scales, 1.0f, NULL, 1, 16, 12) == 0);
    E8P_CHECK(e8p_gemv(packed, table, x, scales, 1.0f, out, 0, 16, 12) == 0);
    E8P_CHECK(e8p_gemv(packed, table, x, scales, 1.0f, out, 1, 0, 12) == 0);
    E8P_CHECK(e8p_gemv(packed, table, x, scales, 1.0f, out, 1, 8, 12) == 0);
    E8P_CHECK(e8p_gemv(packed, table, x, scales, 1.0f, out, 1, 9, 16) == 0);
    E8P_CHECK(e8p_gemv(packed, table, x, scales, 1.0f, out, 1, 65544, 16) == 0);
    E8P_CHECK(e8p_gemv(packed, table, x, scales, 1.0f, out, 1, 16, 8) == 0);
    E8P_CHECK(e8p_gemv(packed, table, x, scales, 1.0f, out, SIZE_MAX, 16, 12) == 0);
    E8P_CHECK(e8p_gemv(packed, table, x, scales, 1.0f, out, SIZE_MAX / sizeof(float) + 1, 8, 16) == 0);
}

int main(void)
{
    int8_t table12[16 * 8];
    int8_t table16[256 * 8];
    make_test_table(16, table12);
    make_test_table(256, table16);

    test_decode_all(table12, 12);
    test_decode_all(table16, 16);

    test_gemv_case(table12, 12, 5, 16, 1.0f, 0);
    test_gemv_case(table12, 12, 5, 32, 0.75f, 0);
    test_gemv_case(table12, 12, 5, 48, -0.5f, 0);
    test_gemv_case(table12, 12, 3, 80, 1.25f, 0);
    test_gemv_case(table12, 12, 2, 64, 1.0f, 1);
    test_gemv_case(table16, 16, 5, 8, 1.0f, 0);
    test_gemv_case(table16, 16, 5, 24, 0.75f, 0);
    test_gemv_case(table16, 16, 5, 32, -0.5f, 0);
    test_gemv_case(table16, 16, 4, 40, 1.25f, 0);
    test_gemv_case(table16, 16, 2, 64, 1.0f, 1);
    test_gemv_case(table16, 16, 1, 65536, 1.0f, 1);
    test_gemv_exhaustive_words(table12, 12);
    test_gemv_exhaustive_words(table16, 16);
    test_invalid(table12);

    puts("e8p selftests passed");
    return 0;
}
#endif
