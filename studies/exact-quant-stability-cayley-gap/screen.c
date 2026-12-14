/* Exact integer screens for the pencils and rational gate in README.md.
   Input bounds are part of the overflow proof. No rounded decisions. */
#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int64_t i64;
enum { U = 1 << 21, SCALE = 64 * 63 };
static const i64 base[] = {0, 0, U + 1, 2080704, 7 * U / 8 + 1};

static i64 square(i64 z) { return z * z; }
static i64 magnitude(i64 z) { return z < 0 ? -z : z; }
static i64 excess(i64 z, i64 radius) { return z > radius ? z - radius : 0; }

typedef struct {
    i64 a, b, k;
    int n;
} Pencil;

typedef struct {
    uint64_t visits, digest;
    int emit;
} Run;

/* The three completed squares have a common scale of 4032 U^2.
   |x-a|, |y-b| <= 13U/32, k < 2U. Even (63(y-b)-k)^2 < (28U)^2.
   The largest positive term is below 4096 (2U)^2 < 2^57. */
static i64 maximum(Pencil p, i64 x, i64 y, i64 rx, i64 ry)
{
    i64 u = excess(magnitude(x - p.a), rx);
    i64 v = y - p.b;
    if (p.n == 3) {
        i64 distance = excess(magnitude(63 * v - p.k), 63 * ry);
        return 4096 * square(p.k) - SCALE * square(u) - square(distance);
    }
    i64 shift = p.n == 4 ? U / 8 : 0;
    i64 distance = excess(magnitude(v - shift), ry);
    return SCALE * (square(p.k + shift) - square(u) - square(distance));
}

enum verdict { COVER, WITNESS, UNKNOWN, SPLIT };

static enum verdict visit(Pencil p, i64 x, i64 y, i64 rx, i64 ry,
                          int depth, Run *run)
{
    static const char *const tags[] = {"cover", "witness", "unknown", "split"};
    const i64 one = SCALE * square(U);
    i64 high = maximum(p, x, y, rx, ry);
    i64 mid = maximum(p, x, y, 0, 0);
    enum verdict tag = high <= one - (i64)SCALE * U ? COVER :
                       mid > one ? WITNESS : depth == 0 ? UNKNOWN : SPLIT;
    ++run->visits;
    run->digest += (uint64_t)high ^ (uint64_t)mid ^ (uint64_t)tag;
    if (run->emit) {
        printf("%s %" PRId64 " %" PRId64 " %" PRId64 " %" PRId64 "\n",
               tags[tag], x, y, high, mid);
    }
    if (tag != SPLIT)
        return tag;

    /* At most 16 halvings per axis, so every midpoint is integral. */
    i64 dx = 0, dy = 0;
    if (rx == ry) {
        rx /= 2;
        dx = rx;
    } else {
        ry /= 2;
        dy = ry;
    }
    enum verdict lo = visit(p, x-dx, y-dy, rx, ry, depth-1, run);
    if (lo == WITNESS)
        return lo;
    enum verdict hi = visit(p, x+dx, y+dy, rx, ry, depth-1, run);
    return hi == COVER ? lo : hi;
}

typedef struct {
    i64 lo, hi, den;
    int unique;
} Image;

/* Krawczyk image in 1/768 units for (x-h)(1+x^2) - gx = 0.
   For inputs of magnitude <= 4096: |D| < 2^27, each numerator < 2^40.
   Enclose the square and linear derivative terms separately, as in
   the interval Jacobian. Their maximal deviations add at the upper
   endpoint of the interval sum. */
static Image refine(i64 m, i64 r, i64 g, i64 h)
{
    const i64 s = 768;
    i64 d = 3 * square(m) - 2 * h * m + (s - g) * s;
    i64 den = magnitude(d);
    i64 centre = (2 * m - h) * square(m) + h * square(s);
    if (d < 0)
        centre = -centre;
    i64 width = square(r) * (6 * magnitude(m) + 3 * r + 2 * magnitude(h));
    i64 lo = centre - width, hi = centre + width;
    int unique = den && (m - r) * den < lo && hi < (m + r) * den;
    return (Image){lo, hi, den, unique};
}

static void fraction(i64 num, i64 den)
{
    i64 a = magnitude(num), b = den;
    while (b) {
        i64 t = a % b;
        a = b;
        b = t;
    }
    printf("%" PRId64 "/%" PRId64, num / a, den / a);
}

static int parse(char *s, long *out, int count)
{
    for (int i = 0; i < count; ++i) {
        char *end;
        if (!isspace((unsigned char)*s))
            return 0;
        errno = 0;
        long value = strtol(s, &end, 10);
        if (errno || s == end || value < -8192 || value > 8192)
            return 0;
        out[i] = value;
        s = end;
    }
    while (isspace((unsigned char)*s))
        ++s;
    return !*s;
}

static int process(char *line)
{
    long v[5];
    if (line[0] == 'B' && parse(line+1, v, 5)) {
        int n = (int)v[0];
        if (n < 2 || n > 4 || magnitude(v[1]) > 80 || magnitude(v[2]) > 80 ||
            v[4] < 0 || v[4] > 32)
            return 0;
        Pencil p = {v[1]*(U/512), v[2]*(U/512), base[n]+v[3], n};
        Run run = {0, 0, 1};
        enum verdict result = visit(p, 0, 0, U/4, U/4, (int)v[4], &run);
        puts(result == COVER ? "stable" : result == WITNESS ? "unstable" : "unresolved");
        return 1;
    }
    if (line[0] == 'K' && parse(line+1, v, 4)) {
        if (magnitude(v[0]) > 4096 || v[1] < 1 || v[1] > 4096 ||
            magnitude(v[2]) > 4096 || magnitude(v[3]) > 4096)
            return 0;
        Image k = refine(v[0], v[1], v[2], v[3]);
        if (!k.den) {
            puts("singular");
        } else {
            fraction(k.lo, k.den);
            putchar(' ');
            fraction(k.hi, k.den);
            printf(" %d\n", k.unique);
        }
        return 1;
    }
    return 0;
}

/* Keep the entire traversal and both image endpoints observable. Unsigned
   wraparound is deliberate and confined to the benchmark checksum. */
static int benchmark(int trees)
{
    Run run = {0, 0, 0};
    if (trees) {
        for (int i = 0; i < 300000; ++i) {
            int n = 2 + i % 3;
            Pencil p = {(i%161-80)*(U/512), (i/161%161-80)*(U/512),
                        base[n] + i/25921%8 - 2, n};
            enum verdict result = visit(p, 0, 0, U/4, U/4, 18, &run);
            run.digest += (uint64_t)result;
        }
    } else {
        for (int i = 0; i < 8000000; ++i) {
            Image k = refine(i%2049-1024, 1+i/2049%64,
                             i/131136%31+753, i%513-256);
            ++run.visits;
            run.digest += (uint64_t)k.lo ^ (uint64_t)k.hi ^ (uint64_t)k.den ^ (uint64_t)k.unique;
        }
    }
    printf("%" PRIu64 " %" PRIu64 "\n", run.visits, run.digest);
    return 0;
}

int main(int argc, char **argv)
{
    if (argc == 2 && strcmp(argv[1], "boxes") == 0)
        return benchmark(1);
    if (argc == 2 && strcmp(argv[1], "roots") == 0)
        return benchmark(0);
    if (argc != 1)
        return 2;
    char line[160];
    while (fgets(line, sizeof line, stdin)) {
        if (!strchr(line, '\n') || !process(line)) {
            fputs("invalid screen request\n", stderr);
            return 2;
        }
    }
    return ferror(stdin) || fflush(stdout) == EOF;
}
