/* Native-endian companion to oracle.py. All arithmetic is on integer codes. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { LIMIT = 120000, LANES = 4 };
#define UNIT (INT64_C(1) << 35)

typedef struct {
    int16_t bits, d, x, y, n, shrink, slots, tokens, delay;
    int16_t state[LANES], bias, half, epsilon;
} Record;

typedef struct {
    int64_t den, t, peak, bias, step;
    int32_t u[LANES], v[LANES], state[LANES];
    int32_t slots, tokens, delay, zero;
} Input;

typedef struct {
    uint16_t flags, affine;
    int16_t code[LANES];
} Result;

_Static_assert(sizeof(Record) == 32 && sizeof(Result) == 12, "record layout");
static Input table[LIMIT];
static const Input *volatile batch = table;

static void fail(const char *message)
{
    fprintf(stderr, "%s\n", message);
    exit(EXIT_FAILURE);
}

/* Decode the box coordinates and affine scales once, before replay. Zero
   padding means the same four-lane kernel covers each of the three sizes. */
static void prepare(Input *a, Record r)
{
    int b = r.bits, d = r.d, n = r.n;
    if ((b != 4 && b != 6 && b != 8) || d < 2 || d > 4 ||
        n < 1 || n > 63 || abs(r.x) > n || abs(r.y) > n ||
        r.shrink < 0 || r.shrink > 2052 || abs(r.half) > 2 ||
        abs(r.epsilon) > 1 || r.slots < 0 || r.tokens != 4096 ||
        r.delay != r.tokens + 2 + 3*d*(b/2))
        fail("invalid input");

    const int peak_eighths[] = {0, 0, 4, -5, 3};
    int64_t x = (int64_t)r.x * (1 << (16 - b)), y = r.y;
    int64_t h = (int64_t)n * peak_eighths[d] * (1 << (13 - b));
    int64_t w[] = {x, y, x + y, x - y};
    int64_t c = 16384 * n;

    a->den = UNIT * n * n;
    a->peak = (UNIT + (1 << (4 - b/2)) - r.shrink) * n * n;
    a->t = a->peak - d * 8 * c * c;
    for (int i = 0; i < d; ++i) {
        if (r.bias && r.state[i])
            fail("large bias reserved for zero-state boundary probes");
        int64_t target = i == 1 ? 0 : h;
        a->t += 8 * target * (2 * w[i] - target);
        a->u[i] = (int32_t)(8 * (w[i] + c));
        a->v[i] = (int32_t)(w[i] - c);
        a->state[i] = r.state[i];
    }
    a->zero = (1 << (b - 1)) - 1;
    a->step = (a->peak - d * 8 * c * c - (d - 1) * 8 * h * h) * (1 << (16 - b));
    if (abs(r.half) == 2 && r.bias)
        fail("mixed boundary probes");
    a->bias = r.bias * a->den + r.epsilon
            + (abs(r.half) == 2 ? r.half * (a->step / 4) : r.half * (a->den / 2));
    a->tokens = r.tokens;
    a->slots = r.slots;
    a->delay = r.delay;
}

static inline int32_t nearest(int64_t x, int64_t den)
{
    /* |x| < 2^63. Round the magnitude, then restore the sign. */
    uint64_t mag = x < 0 ? -(uint64_t)x : (uint64_t)x;
    uint64_t step = (uint64_t)den;
    uint64_t q = mag / step;
    /* Above half, or exactly half with an odd quotient. */
    q += 2 * (mag % step) + (q & 1) > step;
    return x < 0 ? -(int32_t)q : (int32_t)q;
}

static inline int16_t requantise(int64_t x, int64_t den, uint16_t *flags, int lane)
{
    int32_t z = nearest(x, den);
    int32_t guard = (z < -32768 || z > 32767) + 2 * (x < 0) + 4 * (x > 0);
    *flags |= guard << (4 + 3 * lane);
    return z < -32768 ? -32768 : (z > 32767 ? 32767 : z);
}

static inline int64_t dot4(const int32_t *x, const int32_t *y)
{
    return (int64_t)x[0] * y[0] + (int64_t)x[1] * y[1]
         + (int64_t)x[2] * y[2] + (int64_t)x[3] * y[3];
}

/* The oracle proves positivity and identifies a binding tag-credit circuit.
   Recompute both mode tests, the cycle inequality and the whole Q15 step. */
static inline Result check(Input a)
{
    int64_t lam = a.t - dot4(a.u, a.v);
    int64_t proj = dot4(a.v, a.state);
    int64_t radius = a.den - (a.den >> 24);
    Result r;
    r.flags = (a.t < a.den && lam < a.den)
            + 2 * (a.t <= radius && lam <= radius)
            + 4 * (a.peak <= radius)
            + 8 * (a.tokens + a.slots >= a.delay);
    int64_t t = a.t, den = a.den;
    int64_t first = t*a.state[0] - a.u[0]*proj + a.bias;
    int32_t code = a.zero + nearest(first, a.step);
    int32_t top = 2 * a.zero + 1;
    r.affine = code < 0 ? 0 : (code > top ? top : code);
    r.code[0] = requantise(first, den, &r.flags, 0);
    r.code[1] = requantise(t*a.state[1] - a.u[1]*proj, den, &r.flags, 1);
    r.code[2] = requantise(t*a.state[2] - a.u[2]*proj, den, &r.flags, 2);
    r.code[3] = requantise(t*a.state[3] - a.u[3]*proj, den, &r.flags, 3);
    return r;
}

static uint64_t fold(uint64_t sum, Result r)
{
    uint64_t a = (uint32_t)r.code[0] + ((uint64_t)(uint32_t)r.code[1] << 32);
    uint64_t b = (uint32_t)r.code[2] + ((uint64_t)(uint32_t)r.code[3] << 32);
    return sum * 31 + (a ^ (b * 17)) + r.flags + ((uint64_t)r.affine << 16);
}

int main(void)
{
    size_t count = 0;
    Record raw;
    size_t bytes;
    while ((bytes = fread(&raw, 1, sizeof raw, stdin)) != 0) {
        if (count == LIMIT || bytes != sizeof raw)
            fail("bad record length");
        prepare(&table[count++], raw);
    }
    if (ferror(stdin) || count == 0)
        fail("input error");

    uint64_t reference = 0;
    for (size_t i = 0; i < count; ++i) {
        Result r = check(table[i]);
        if (fwrite(&r, sizeof r, 1, stdout) != 1)
            fail("output error");
        reference = fold(reference, r);
    }
    if (fflush(stdout))
        fail("flush error");

    /* Same kernel and rows, excluding parsing and I/O. Each pass is checked. */
    const size_t passes = 1 + 8000000 / count;
    clock_t start = clock();
    for (size_t p = 0; p < passes; ++p) {
        const Input *rows = batch;
        uint64_t sum = 0;
        for (size_t i = 0; i < count; ++i)
            sum = fold(sum, check(rows[i]));
        if (sum != reference)
            fail("timed replay differs");
    }
    clock_t end = clock();
    if (start == (clock_t)-1 || end <= start)
        fail("clock unavailable");
    uint64_t rate = passes * count * (uint64_t)CLOCKS_PER_SEC / (end - start);
    fprintf(stderr, "%zu rows, %llu joint checks/s (single-thread CPU time)\n",
            count, (unsigned long long)rate);
    if (rate < 10000000)
        fail("below ten million checks/s");
    return 0;
}
