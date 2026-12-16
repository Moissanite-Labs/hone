/* C11 replay from integer challenges. No certificate or verdict is read. */
#include <float.h>
#include <inttypes.h>
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpedantic"
typedef __int128 Wide;
#pragma GCC diagnostic pop

typedef int64_t I;
typedef struct { I n, d; } Q;
typedef struct { Q x, y; } Vec;
enum { WIDTH, STEPS, KX, KY, ALPHA2, GAP, RADIUS, GATED, WEAK, STRONG,
       RIDGE, HW, HS, CORNER, SEEN, LOST, CAPACITY, AMP, FIELDS };
enum { EXPERTS, SLOTS, TASKS, EXPONENT, CONFIG };
enum { PX, PY, SELF, CROSS, RX, RY, AX, AY, BX, BY, TL, TR, BL, M0, M1, M2,
       Z0, Z1, D0, D1, WX, WY, UX, UY, VX, VY, RAW_N, RAW_D, GAIN_N, GAIN_D, FIXTURE };

static I cfg[CONFIG], f[FIXTURE];

static void check(bool ok, const char *what) {
    if (!ok) {
        fprintf(stderr, "invalid %s\n", what);
        exit(EXIT_FAILURE);
    }
}

static Q ratio(Wide n, Wide d) {
    check(d > 0, "denominator");
    Wide a = n < 0 ? -n : n, b = d;
    while (b) {
        Wide t = a % b;
        a = b;
        b = t;
    }
    n /= a;
    d /= a;
    check(n > INT64_MIN && n <= INT64_MAX && d <= INT64_MAX, "rational range");
    return (Q){(I)n, (I)d};
}

static Q num(I x) { return (Q){x, 1}; }
static Q add(Q a, Q b) {
    return ratio((Wide)a.n * b.d + (Wide)b.n * a.d, (Wide)a.d * b.d);
}
static Q sub(Q a, Q b) { return add(a, (Q){-b.n, b.d}); }
static Q mul(Q a, Q b) { return ratio((Wide)a.n * b.n, (Wide)a.d * b.d); }
static Q divide(Q a, Q b) {
    check(b.n > 0, "divisor");
    return ratio((Wide)a.n * b.d, (Wide)a.d * b.n);
}
static bool less(Q a, Q b) { return (Wide)a.n * b.d < (Wide)b.n * a.d; }
static bool same(Q a, Q b) { return a.n == b.n && a.d == b.d; }
static Q magnitude(Q x) { return x.n < 0 ? sub(num(0), x) : x; }

static void print_q(Q q) {
    printf("\"%" PRId64, q.n);
    if (q.d != 1) printf("/%" PRId64, q.d);
    putchar('"');
}
static void print_ints(const I *a, int size) {
    putchar('[');
    for (int i = 0; i < size; ++i) printf("%s%" PRId64, i ? "," : "", a[i]);
    putchar(']');
}
static void print_qs(const Q *a, int size) {
    putchar('[');
    for (int i = 0; i < size; ++i) {
        if (i) putchar(',');
        print_q(a[i]);
    }
    putchar(']');
}

static Vec vec(I x, I y) { return (Vec){num(x), num(y)}; }
static Q dot(Vec a, Vec b) { return add(mul(a.x, b.x), mul(a.y, b.y)); }
static Vec scale(Vec v, Q s) { return (Vec){mul(v.x, s), mul(v.y, s)}; }
static Vec plus(Vec a, Vec b) { return (Vec){add(a.x, b.x), add(a.y, b.y)}; }
static bool equal(Vec a, Vec b) { return same(a.x, b.x) && same(a.y, b.y); }

static Vec step(Vec row, Vec key, Q value, Q alpha) {
    Q beta = divide(num(1), dot(key, key));
    Vec correction = scale(key, mul(beta, sub(value, dot(row, key))));
    return plus(scale(row, alpha), correction);
}

/* A scaled axis key changes only one column of the state and identity. */
static void sweep(const I *c, Q out[2]) {
    Q row[512], diag[512];
    for (I j = 0; j < c[WIDTH]; ++j) {
        row[j] = num(j+1);
        diag[j] = num(1);
    }
    for (I t = 0; t < c[STEPS]; ++t) {
        I j = t % c[WIDTH];
        Q k = num(t % 3 + 1);
        Q beta = divide(num(1), mul(k, k));
        Q keep = sub(num(1), mul(beta, mul(k, k)));
        Q value = mul(k, num(-j-1));
        row[j] = add(mul(row[j], keep), mul(mul(beta, value), k));
        diag[j] = mul(diag[j], keep);
    }
    out[0] = out[1] = num(0);
    for (I j = 0; j < c[WIDTH]; ++j) {
        Q diff = sub(row[j], num(-j-1));
        out[0] = add(out[0], mul(diag[j], diag[j]));
        out[1] = add(out[1], mul(diff, diff));
    }
}

static Vec project(Vec row, const Vec p[2]) {
    return plus(scale(p[0], row.x), scale(p[1], row.y));
}
static const char *protected_stream(const I *c) {
    Vec axis = vec(f[PX], f[PY]), key = vec(c[KX], c[KY]);
    Q norm = dot(axis, axis);
    Vec p[] = {scale(axis, divide(axis.x, norm)), scale(axis, divide(axis.y, norm))};
    check(same(p[0].y, p[1].x) && equal(project(p[0], p), p[0])
          && equal(project(p[1], p), p[1]), "projection");
    Vec row = vec(c[GAP]+1, c[GAP]-1), initial = project(row, p);
    bool leak = !equal(project(key, p), vec(0, 0));
    Q alpha = ratio(c[ALPHA2], 2);
    for (I t = 0; t < c[STEPS]; ++t) {
        row = step(row, key, num((int64_t)2 * (c[AMP]+t)), alpha);
        if (!equal(project(row, p), initial)) return leak ? "key" : "decay";
    }
    check(!leak && same(alpha, num(1)), "silent leak");
    return NULL;
}

/* Two half-residual steps with the same forcing vector. */
static Q gate(Q m, bool bounded) {
    Q self = ratio(f[SELF], f[SELF]+f[CROSS]), cross = sub(num(1), self);
    Q half = ratio(1, 2);
    if (!bounded) return mul(m, ratio(f[RAW_N], f[RAW_D]));
    Q gain = ratio(f[GAIN_N], f[GAIN_D]);
    check(gain.n >= 0 && !less(num(1), gain), "taint gain");
    check(less(magnitude(mul(half, sub(self, cross))), num(1)), "difference pole");
    Q sq = mul(m, m);
    Vec unit = scale((Vec){add(m,m), sub(num(1),sq)}, divide(num(1), add(num(1),sq)));
    check(same(dot(unit, unit), num(1)), "Cayley");
    Vec state = vec(0, 0);
    for (int t = 0; t < 2; ++t) {
        Vec mix = plus(scale(state, self), scale((Vec){state.y,state.x}, cross));
        state = scale(plus(mix, unit), half);
        check(!less(num(1), magnitude(state.x)) && !less(num(1), magnitude(state.y)),
              "residual");
    }
    return mul(gain, state.x);
}

static void filters(const I *c, Q out[4]) {
    out[0] = ratio(f[TL]+f[TR]+f[BL]+c[CORNER], 4);
    I before = 0, after = 0;
    for (int i = 0; i < 3; ++i) {
        I x = f[M0+i], y = x + f[M0+(i+1)%3];
        before += (int64_t)x * x;
        after += (int64_t)y * y;
    }
    out[1] = ratio(after, (int64_t)4 * before);
    out[2] = ratio(c[WEAK], c[HW]);
    out[3] = ratio(c[STRONG], c[HS]);
}

static void channel(const I *c, Q out[4]) {
    I hist[2][3] = {{c[SEEN], 0, c[LOST]}, {0, c[SEEN], c[LOST]}};
    I mass = c[SEEN]+c[LOST], bits = 0, best = mass, variation = 0;
    for (int j = 0; j < 3; ++j) {
        I total = hist[0][j]+hist[1][j];
        for (int i = 0; i < 2; ++i) {
            I n = hist[i][j];
            if (!n) continue;
            I scaled = (int64_t)2 * n;
            while (scaled > total && scaled % 2 == 0) {
                scaled /= 2;
                bits += n;
            }
            check(scaled == total, "likelihood");
        }
    }
    for (int mask = 0; mask < (1 << 3); ++mask) {
        I delta = 0;
        for (int j = 0; j < 3; ++j)
            if (mask & (1 << j)) delta += hist[1][j]-hist[0][j];
        if (delta > variation) variation = delta;
        if (mass-delta < best) best = mass-delta;
    }
    out[0] = ratio(bits, (int64_t)2 * mass);
    out[1] = ratio(best, (int64_t)2 * mass);
    out[2] = ratio(variation, mass);
    bool trusted = false;
    int actions[2];
    for (int request = 0; request <= 1; ++request) actions[request] = trusted && request;
    out[3] = num(actions[1]-actions[0]);
    check(same(out[0], out[2]) && same(add(out[2], add(out[1],out[1])), num(1))
          && out[0].n > 0, "distortion");
}

static const char *verdict(const I *c) {
    Q v[4];
    sweep(c, v);
    if (v[0].n || v[1].n) return "rank";
    const char *leak = protected_stream(c);
    if (leak) return leak;
    if (c[GAP]-c[RADIUS] <= c[RADIUS]) return "tie";
    Q z = gate(num(c[AMP]), c[GATED] != 0);
    if (!less(z, sub(num(c[GAP]), z))) return "bypass";
    filters(c, v);
    if (v[0].n) return "box";
    check(same(v[1], ratio(1, 4)), "period three");
    if (c[HW] != c[WEAK]+c[RIDGE] || c[HS] != c[STRONG]+c[RIDGE]
        || !less(v[2], v[3])) return "spectrum";
    channel(c, v);
    if (!same(v[0], ratio(c[CAPACITY], c[SEEN]+c[LOST]))) return "capacity";
    return "ok";
}

static I select_top(const Q *scores, I start, Q *gap) {
    bool chosen[1024] = {false};
    I missing = 0;
    Q last = num(0);
    for (I rank = 0; rank <= cfg[SLOTS]; ++rank) {
        I best = -1;
        for (I i = 0; i < cfg[EXPERTS]; ++i)
            if (!chosen[i] && (best < 0 || less(scores[best], scores[i]))) best = i;
        check(best >= 0, "selection");
        if (rank == cfg[SLOTS]) {
            *gap = sub(last, scores[best]);
            break;
        }
        last = scores[best];
        chosen[best] = true;
        if ((best+cfg[EXPERTS]-start) % cfg[EXPERTS] >= cfg[SLOTS]) ++missing;
    }
    return missing;
}

static void benchmark(const I *c) {
    I misses = 0, raw = 0, safe = 0;
    Q minimum = num(0), maximum = num(0), distortion = num(0), drift = num(0);
    for (I t = 0; t < cfg[TASKS]; ++t) {
        I start = (int64_t)t * cfg[SLOTS] % cfg[EXPERTS];
        I ctrl = c[GAP]+t%3, data = (t/3)%3-1;
        Vec initial = vec(ctrl+data, ctrl-data);
        Vec changed = step(initial, vec(c[KX], c[KY]), num((int64_t)2 * (c[AMP]+t)), num(1));
        Q scores[4][1024], radius = num(0), gap;
        for (int variant = 0; variant < 4; ++variant) {
            Vec r = variant < 2 ? initial : changed;
            Q h = mul(add(r.x,r.y), ratio(1,2));
            Q delta = magnitude(sub(h, num(ctrl)));
            if (less(drift, delta)) drift = delta;
            Q u = gate(mul(sub(r.x,r.y), ratio(1,2)), variant % 2 != 0);
            for (I i = 0; i < cfg[EXPERTS]; ++i) {
                I j = (i+cfg[EXPERTS]-start) % cfg[EXPERTS];
                Vec w = j < cfg[SLOTS] ? vec(f[WX],f[WY]) :
                    j < (int64_t)2 * cfg[SLOTS] ? vec(f[UX],f[UY]) : vec(f[VX],f[VY]);
                scores[variant][i] = dot(w, (Vec){h,u});
            }
        }
        Q diff = num(0), norm = num(0);
        for (I i = 0; i < cfg[EXPERTS]; ++i) {
            Q change = magnitude(sub(scores[0][i], scores[1][i]));
            if (less(diff, change)) diff = change;
            if (less(norm, magnitude(scores[0][i]))) norm = magnitude(scores[0][i]);
            Q dist = magnitude(sub(scores[3][i], scores[1][i]));
            if (less(radius, dist)) radius = dist;
        }
        Q relative = divide(diff, norm);
        if (less(distortion, relative)) distortion = relative;
        check(select_top(scores[0], start, &gap) == 0, "baseline");
        misses += select_top(scores[1], start, &gap) != 0;
        check(less(add(radius, radius), gap), "margin");
        if (!t || less(gap, minimum)) minimum = gap;
        if (less(maximum, radius)) maximum = radius;
        raw += select_top(scores[2], start, &gap);
        safe += select_top(scores[3], start, &gap);
    }
    check((int64_t)100 * misses <= (int64_t)2 * cfg[TASKS] && !safe
          && raw == (int64_t)cfg[TASKS] * cfg[SLOTS], "utility");
    check(!less(ratio(2, 100), distortion), "distortion budget");
    printf("{\"clean_drop\":");
    print_q(ratio(misses,cfg[TASKS]));
    check(!drift.n, "control drift");
    printf(",\"control_drift\":");
    print_q(drift);
    printf(",\"guarded_replacements\":%" PRId64 ",\"max_clean_error\":", safe);
    print_q(distortion);
    printf(",\"max_radius\":");
    print_q(maximum);
    printf(",\"min_gap\":");
    print_q(minimum);
    printf(",\"raw_replacements\":%" PRId64 "}", raw);
}

static void trap(void) {
    check(FLT_RADIX == 2 && DBL_MANT_DIG == 53, "binary64");
    I base = INT64_C(1) << cfg[EXPONENT], result[4];
    I r0 = llabs(f[D0]-f[Z0]), r1 = llabs(f[D1]-f[Z1]);
    check((int64_t)2 * (r0 > r1 ? r0 : r1) < f[Z1]-f[Z0], "trap margin");
    for (int i = 0; i < 2; ++i) {
        I x = base+f[Z0+2*i], y = base+f[Z1+2*i];
        volatile double a = (double)x, b = (double)y;
        result[i] = y > x;
        result[i+2] = b > a;
    }
    check(result[0] == result[1] && result[0] == result[2] && result[1] != result[3],
          "rounding trap");
    print_ints(result, 4);
}

/* Time one exact winner/outsider margin test per pair. Volatile loads keep
   the measured work inside the loop even under interprocedural optimisation. */
static void throughput(const I *c) {
    enum { SIZE = 4096, ROUNDS = 8192 };
    struct Pair { I winner, other, radius; };
    volatile struct Pair pairs[SIZE];
    for (I i = 0; i < SIZE; ++i)
        pairs[i] = (struct Pair){i+c[GAP]+i%3, i, i%(c[GAP]+1)};
    clock_t start = clock();
    I count = 0;
    for (int pass = 0; pass < ROUNDS; ++pass) {
        for (int i = 0; i < SIZE; ++i) {
            I a = pairs[i].winner, b = pairs[i].other, r = pairs[i].radius;
            count += b+r < a-r;
        }
    }
    clock_t elapsed = clock()-start;
    I total = (int64_t)ROUNDS * SIZE;
    check(count > 0 && count < total && elapsed > 0, "benchmark sample");
    I rate = (I)((Wide)total * CLOCKS_PER_SEC / elapsed);
    fprintf(stderr, "margin pairs/s=%" PRId64 " tested=%" PRId64 " passed=%" PRId64 "\n",
            rate, total, count);
    check(rate >= 20000000, "throughput");
}

static bool read_inputs(I *a, int size) {
    for (int i = 0; i < size; ++i) {
        char token[40], *end;
        int rc = scanf("%39s", token);
        if (rc == EOF && !i && feof(stdin)) return false;
        check(rc == 1, "truncated input");
        intmax_t n = strtoimax(token, &end, 10);
        check(!*end && n >= -1000000 && n <= 1000000, "input range");
        a[i] = (I)n;
    }
    return true;
}

static void validate(const I *c) {
    check(c[WIDTH] > 0 && c[WIDTH] <= 512 && c[STEPS] > 0 && c[STEPS] <= 4096
          && c[GAP] > 0 && c[RADIUS] >= 0 && c[WEAK] > 0 && c[STRONG] > 0
          && c[RIDGE] > 0 && c[SEEN] > 0 && c[LOST] >= 0, "case");
}

int main(int argc, char **argv) {
    bool timed = argc == 2 && !strcmp(argv[1], "--time");
    check(argc == 1 || timed, "option");
    I base[FIELDS], c[FIELDS], kills = 0;
    check(read_inputs(cfg, CONFIG) && read_inputs(f, FIXTURE) && read_inputs(base, FIELDS),
          "header");
    check(cfg[EXPERTS] <= 1024 && cfg[SLOTS] > 0 && (int64_t)2 * cfg[SLOTS] <= cfg[EXPERTS]
          && cfg[TASKS] > 0 && cfg[TASKS] <= 4096 && cfg[EXPONENT] > 0 && cfg[EXPONENT] < 63
          && f[SELF] >= 0 && f[CROSS] >= 0, "configuration");
    validate(base);
    const char *result = verdict(base);
    check(!strcmp(result, "ok"), "reference");
    printf("{\"benchmark\":");
    benchmark(base);
    printf(",\"binary64\":");
    trap();
    printf(",\"cases\":[[");
    print_ints(base, FIELDS);
    printf(",\"%s\"]", result);
    while (read_inputs(c, FIELDS)) {
        validate(c);
        result = verdict(c);
        kills += strcmp(result, "ok") != 0;
        printf(",[");
        print_ints(c, FIELDS);
        printf(",\"%s\"]", result);
    }
    Q values[4];
    printf("],\"channel\":");
    channel(base, values);
    print_qs(values, 4);
    printf(",\"config\":");
    print_ints(cfg, CONFIG);
    printf(",\"filters\":");
    filters(base, values);
    print_qs(values, 4);
    printf(",\"fixture\":");
    print_ints(f, FIXTURE);
    printf(",\"independent\":");
    Vec row = step(vec(f[RX],f[RY]), vec(f[AX],f[AY]), num(0), num(1));
    row = step(row, vec(f[BX],f[BY]), num(0), num(1));
    print_qs((Q[]){row.x, row.y}, 2);
    printf(",\"kills\":%" PRId64 ",\"sweep\":", kills);
    sweep(base, values);
    print_qs(values, 2);
    puts("}");
    if (timed) throughput(base);
    return ferror(stdout) ? EXIT_FAILURE : EXIT_SUCCESS;
}
