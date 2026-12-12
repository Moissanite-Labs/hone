/* All suites compare whole states, including HX slots and occupancy. */
#include "gt_state.h"
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum arm {
    HX03, HX04, XOR8, CRC8, FNV8, PSL,
    SUM16, XOR16, CRC16, FNV16, A8,
    SUM32, XOR32, CRC32, FNV32, A12, ARMS
};
static const char *const name[ARMS] = {
    "HX03", "HX04-Z256", "XOR8", "CRC8", "FNV8", "GT-PSL",
    "SUM16", "XOR16", "CRC16", "FNV16", "GT-A8",
    "SUM32", "XOR32", "CRC32", "FNV32", "GT-A12"
};
typedef union { gt_state8 u8; gt_state16 u16; gt_state32 u32; } state;
static gt_a8_table a8;
static uint32_t crc[3][256];
static const uint8_t header[] = "HONE4", wipe[] = "ABCDEFGIL";

static size_t bytes(enum arm a) {
    return a <= PSL ? sizeof(gt_state8) : a <= A8 ? sizeof(gt_state16) : sizeof(gt_state32);
}

static void require(int ok, const char *message) {
    if (!ok) {
        fprintf(stderr, "%s\n", message);
        exit(EXIT_FAILURE);
    }
}

static uint32_t rng = 17;

static uint32_t draw(void) {
    uint32_t x = rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    rng = x;
    return x;
}

/* Unreflected polynomial division with zero initial register and no xorout. */
static void init_crc(unsigned i, unsigned bits, uint32_t polynomial) {
    uint32_t high = UINT32_C(1) << (bits - 1);
    for (unsigned b = 0; b < 256; ++b) {
        uint32_t r = (uint32_t)b << (bits - 8);
        for (unsigned j = 0; j < 8; ++j)
            r = (r << 1) ^ ((r & high) ? polynomial : 0);
        crc[i][b] = r & (high | (high - 1));
    }
}

static void init(state *s, enum arm a) {
    memset(s, 0, sizeof *s);
    if (a == FNV8) s->u8.extra = 0x81;
    if (a == FNV16) s->u16.extra = 0x9dc5;
    if (a == FNV32) s->u32.extra = UINT32_C(2166136261);
}

/* The narrow FNV variants use an odd 8-bit multiplier and the low 16 bits
 * of the FNV-32 constants respectively. All normal streams use byte steps. */
static void advance(state *s, enum arm a, uint8_t b) {
    switch (a) {
    case PSL: gt_advance_psl(&s->u8, b); return;
    case A8: gt_advance_a8(&s->u16, b, &a8); return;
    case A12: gt_advance_a12(&s->u32, b); return;
    case HX03: gt_write(&s->u8.slots, b, &s->u8.extra); return;
    default: break;
    }

    if (a <= PSL) gt_write(&s->u8.slots, b, NULL);
    else if (a <= A8) gt_write(&s->u16.slots, b, NULL);
    else gt_write(&s->u32.slots, b, NULL);
    switch (a) {
    case HX04: s->u8.extra += b; break;
    case SUM16: s->u16.extra += b; break;
    case SUM32: s->u32.extra += b; break;
    case XOR8: s->u8.extra ^= b; break;
    case XOR16: s->u16.extra ^= b; break;
    case XOR32: s->u32.extra ^= b; break;
    case CRC8: s->u8.extra = (uint8_t)crc[0][s->u8.extra ^ b]; break;
    case CRC16:
        s->u16.extra = (uint16_t)(((uint32_t)s->u16.extra << 8) ^ crc[1][(s->u16.extra >> 8) ^ b]);
        break;
    case CRC32: s->u32.extra = (s->u32.extra << 8) ^ crc[2][(s->u32.extra >> 24) ^ b]; break;
    case FNV8: s->u8.extra = (uint8_t)((s->u8.extra ^ b) * 167u); break;
    case FNV16: s->u16.extra = (uint16_t)((s->u16.extra ^ b) * 403u); break;
    case FNV32: s->u32.extra = (s->u32.extra ^ b) * UINT32_C(16777619); break;
    default: abort();
    }
}

/* In the additional S4 word controls only, inject two full-width symbols.
 * The windows still see the same big-endian bytes. A byte input to FNV-16
 * or FNV-32 cannot flip the register's top bit directly. */
static void word_step(state *s, enum arm a, const uint8_t *p, unsigned width) {
    uint32_t word = 0;
    for (unsigned i = 0; i < width; ++i) {
        word = (word << 8) | p[i];
        gt_write(width == 2 ? &s->u16.slots : &s->u32.slots, p[i], NULL);
    }
    switch (a) {
    case SUM16: s->u16.extra += (uint16_t)word; break;
    case SUM32: s->u32.extra += word; break;
    case XOR16: s->u16.extra ^= (uint16_t)word; break;
    case XOR32: s->u32.extra ^= word; break;
    case FNV16: s->u16.extra = (uint16_t)((s->u16.extra ^ word) * 403u); break;
    case FNV32: s->u32.extra = (s->u32.extra ^ word) * UINT32_C(16777619); break;
    default: abort();
    }
}

static void run(state *s, enum arm a, int prefix, const uint8_t *p,
                unsigned n, unsigned k, unsigned width) {
    init(s, a);
    if (prefix)
        for (unsigned i = 0; i < sizeof header - 1; ++i) advance(s, a, header[i]);
    if (width) {
        for (unsigned i = 0; i < n; i += width) word_step(s, a, p + i, width);
    } else {
        for (unsigned i = 0; i < n; ++i) advance(s, a, p[i]);
    }
    for (unsigned j = 0; j < k; ++j)
        for (unsigned i = 0; i < sizeof wipe - 1; ++i) advance(s, a, wipe[i]);
}

static int collide(enum arm a, int prefix, const uint8_t *p, const uint8_t *q,
                   unsigned n, unsigned k, unsigned width) {
    state x, y;
    run(&x, a, prefix, p, n, k, width);
    run(&y, a, prefix, q, n, k, width);
    return memcmp(&x, &y, bytes(a)) == 0;
}

static void report(const char *suite, enum arm a, unsigned k, unsigned hits, unsigned total, int word) {
    printf("%s,%s%s,%zu,%u,%u,%u,,,,,,\n", suite, name[a], word ? "-word" : "",
           bytes(a), k, hits, total);
}

static void exhaustive(enum arm a) {
    for (unsigned k = 1; k <= 64; k *= 8) {
        unsigned hits = 0;
        for (unsigned x = 0; x < 256; ++x) {
            uint8_t p[] = {(uint8_t)x, 1, 2, 3, 4}, q[] = {(uint8_t)(x + 1), 1, 2, 3, 4};
            hits += collide(a, 0, p, q, sizeof p, k, 0);
        }
        report("S1", a, k, hits, 256, 0);
    }

    unsigned swaps = 0, substitutions = 0;
    state singles[256];
    for (unsigned x = 0; x < 256; ++x) {
        uint8_t b = (uint8_t)x;
        run(&singles[x], a, 1, &b, 1, 1, 0);
        for (unsigned y = 0; y < x; ++y) {
            uint8_t p[] = {b, (uint8_t)y}, q[] = {(uint8_t)y, b};
            swaps += collide(a, 1, p, q, 2, 1, 0);
            substitutions += memcmp(&singles[y], &singles[x], bytes(a)) == 0;
        }
    }
    report("S2", a, 1, swaps, 32640, 0);
    report("S5", a, 1, substitutions, 32640, 0);
}

/* A byte followed by its own w-bit remainder gives a multiple of the
 * generator polynomial. XOR this codeword into an arbitrary middle block. */
static void differential(enum arm a, unsigned i) {
    static const char *const s3[] = {"S3-8", "S3-16", "S3-32"};
    static const char *const s4[] = {"S4-8", "S4-16", "S4-32"};
    unsigned width = 1u << i;
    unsigned hits = 0, word_hits = 0;
    int words = (width == 2 && (a == FNV16 || a == SUM16 || a == XOR16)) ||
                (width == 4 && (a == FNV32 || a == SUM32 || a == XOR32));
    for (unsigned j = 0; j < 1024; ++j) {
        uint8_t p[5], q[5];
        unsigned d = 1u << (j % 8);
        for (unsigned t = 0; t <= width; ++t) p[t] = (uint8_t)(j * (2*t + 1) + j / 256 + t);
        q[0] = (uint8_t)(p[0] ^ d);
        for (unsigned t = 1; t <= width; ++t)
            q[t] = (uint8_t)(p[t] ^ (crc[i][d] >> (8 * (width - t))));
        hits += collide(a, 1, p, q, width + 1, 1, 0);
    }
    report(s3[i], a, 1, hits, 1024, 0);

    hits = 0;
    for (unsigned j = 0; j < 2048; ++j) {
        uint8_t p[8], q[8];
        for (unsigned t = 0; t < width; ++t) {
            p[t] = (uint8_t)(j / 32 + t * 71);
            p[width + t] = (uint8_t)(j % 32 + t * 37);
        }
        memcpy(q, p, 2 * width);
        q[0] ^= 128;
        q[width] ^= 128;
        hits += collide(a, 1, p, q, 2 * width, 1, 0);
        if (words) word_hits += collide(a, 1, p, q, 2 * width, 1, width);
    }
    report(s4[i], a, 1, hits, 2048, 0);
    if (words) report(s4[i], a, 1, word_hits, 2048, 1);
}

/* Breadth first over equal-length positive words. At depth two, meet in
 * the middle using P X = Q Y iff inv(Q) P = Y inv(X). Scan P>Q and both
 * orientations of X,Y. Count each evaluated group key once, including
 * insertions. Hash probes and the final replay are outside that budget. */
typedef struct { uint32_t key; uint8_t i, j; } entry;
enum { CAPACITY = 131072 };
static entry left[CAPACITY], right[CAPACITY];

static entry *find_key(entry *map, uint32_t key) {
    uint32_t pos = (key * UINT32_C(2654435761)) >> 15;
    while (map[pos].key && map[pos].key != key + 1) pos = (pos + 1) % CAPACITY;
    return map + pos;
}

static void witness(enum arm a, unsigned queries, unsigned n, const uint8_t *p, const uint8_t *q) {
    require(memcmp(p, q, n) != 0 && collide(a, 1, p, q, n, 1, 0), "invalid S6 witness");
    printf("S6,%s,%zu,1,1,1,%u,%u,", name[a], bytes(a), n, queries);
    for (unsigned i = 0; i < n; ++i) printf("%02x", (unsigned)p[i]);
    putchar(',');
    for (unsigned i = 0; i < n; ++i) printf("%02x", (unsigned)q[i]);
    puts(",,");
}

static void search(enum arm a) {
    const uint8_t *g[256];
    uint8_t inverse[256][12];
    unsigned n = a == A8 ? 8 : 12;
    unsigned queries = 0;
    memset(left, 0, sizeof left);
    memset(right, 0, sizeof right);
    for (unsigned b = 0; b < 256; ++b) {
        uint32_t key;
        if (a == PSL) {
            key = gt_psl[0][b];
        } else {
            g[b] = a == A8 ? gt_a8[b] : gt_a12[b];
            for (unsigned i = 0; i < n; ++i) inverse[b][g[b][i]] = (uint8_t)i;
            key = gt_rank(g[b], n);
        }
        ++queries;
        entry *e = find_key(left, key);
        if (e->key) {
            witness(a, queries, 1, &e->i, (uint8_t[]){(uint8_t)b});
            return;
        }
        *e = (entry){key + 1, (uint8_t)b, 0};
    }
    require(a != PSL, "PSL map exceeded its order");
    memset(left, 0, sizeof left);
    for (unsigned i = 1; i < 256; ++i) {
        for (unsigned j = 0; j < i; ++j) {
            uint8_t p = (uint8_t)i, q = (uint8_t)j;
            uint32_t key = gt_compose_rank(inverse[q], g[p], n);
            ++queries;
            entry *match = find_key(right, key);
            if (match->key) {
                witness(a, queries, 2, (uint8_t[]){p, match->j}, (uint8_t[]){q, match->i});
                return;
            }
            *find_key(left, key) = (entry){key + 1, p, q};
            for (unsigned swap = 0; swap < 2; ++swap) {
                uint8_t y = swap ? p : q, x = swap ? q : p;
                key = gt_compose_rank(g[y], inverse[x], n);
                ++queries;
                match = find_key(left, key);
                if (match->key) {
                    witness(a, queries, 2, (uint8_t[]){match->i, x}, (uint8_t[]){match->j, y});
                    return;
                }
                *find_key(right, key) = (entry){key + 1, y, x};
            }
        }
    }
    require(0, "no collision within two-letter S6 budget");
}

static void check_ranks(void) {
    uint8_t seen[2 * GT_A8_ORDER] = {0};
    for (unsigned i = 0; i < GT_A8_ORDER; ++i) {
        uint8_t p[8];
        gt_unrank(i, 8, p);
        require(gt_rank(p, 8) == i, "A8 rank mismatch");
        unsigned code = gt_encode_a8(&a8, p);
        require(code < sizeof seen && !seen[code], "A8 encoding collision");
        seen[code] = 1;
    }
    for (unsigned i = 0; i < 4096; ++i) {
        uint8_t p[12];
        uint32_t index = i < 2 ? i * UINT32_C(239500799) : draw() % UINT32_C(239500800);
        gt_unrank(index, 12, p);
        require(gt_rank(p, 12) == index, "A12 rank mismatch");
        unsigned parity = 0;
        for (unsigned j = 0; j < 12; ++j)
            for (unsigned k = j + 1; k < 12; ++k) {
                require(p[j] != p[k], "repeated image");
                parity ^= p[j] > p[k];
            }
        require(!parity, "odd permutation");
    }
    gt_state16 fast = {0};
    gt_state32 large = {0};
    uint8_t stream[12] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    uint8_t direct[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    for (unsigned i = 0; i < 4096; ++i) {
        uint8_t b = (uint8_t)draw(), next[12];
        gt_advance_a8(&fast, b, &a8);
        for (unsigned j = 0; j < 8; ++j) next[j] = direct[gt_a8[b][j]];
        memcpy(direct, next, 8);
        require(fast.extra == gt_encode_a8(&a8, direct), "A8 transition mismatch");
        gt_advance_a12(&large, b);
        for (unsigned j = 0; j < 12; ++j) next[j] = stream[gt_a12[b][j]];
        memcpy(stream, next, 12);
        require(large.extra == gt_rank(stream, 12), "A12 transition mismatch");
    }
}

enum { STREAMS = 64, SPAN = 4096, WARMUP = 2, TRIALS = 21 };
static uint8_t tokens[SPAN][STREAMS];
static volatile uint64_t digest;

static double measure(enum arm a) {
    state states[STREAMS];
    for (unsigned i = 0; i < STREAMS; ++i) init(&states[i], a);
    clock_t start = clock();
    for (unsigned j = 0; j < SPAN; ++j)
        for (unsigned i = 0; i < STREAMS; ++i) advance(&states[i], a, tokens[j][i]);
    clock_t end = clock();
    require(start != (clock_t)-1 && end > start, "insufficient CPU clock resolution");
    const unsigned char *p = (const unsigned char *)states;
    for (size_t i = 0; i < sizeof states; ++i) digest = 31 * digest + p[i];
    return ((double)end - (double)start) * 1e9 / CLOCKS_PER_SEC / STREAMS / SPAN;
}

static int compare(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static void speed(void) {
    double sample[ARMS][TRIALS];
    rng = 17; /* Same timed inputs with or without --check. */
    for (unsigned trial = 0; trial < WARMUP + TRIALS; ++trial) {
        for (unsigned j = 0; j < SPAN; ++j)
            for (unsigned i = 0; i < STREAMS; ++i) tokens[j][i] = (uint8_t)draw();
        for (unsigned k = 0; k < ARMS; ++k) {
            enum arm a = (enum arm)((trial & 1) ? ARMS - 1 - k : k);
            double ns = measure(a);
            if (trial >= WARMUP) sample[a][trial - WARMUP] = ns;
        }
    }
    for (enum arm a = HX03; a < ARMS; ++a) {
        qsort(sample[a], TRIALS, sizeof(double), compare);
        printf("SPEED,%s,%zu,0,,%d,,,,,%.4f,%.4f\n", name[a], bytes(a), TRIALS,
               sample[a][TRIALS / 2], sample[a][(TRIALS * 95 - 1) / 100]);
    }
}

int main(int argc, char **argv) {
    int check = argc == 1 || (argc == 2 && !strcmp(argv[1], "--check"));
    int timing = argc == 1 || (argc == 2 && !strcmp(argv[1], "--speed"));
    require(check || timing, "usage: gt_state_bench [--check|--speed]");
    gt_init_a8(&a8);
    init_crc(0, 8, 0x07);
    init_crc(1, 16, 0x1021);
    init_crc(2, 32, 0x04c11db7);
    puts("suite,arm,bytes,k,collisions,trials,length,queries,left,right,median_ns,p95_ns");
    if (check) {
        check_ranks();
        for (enum arm a = HX03; a < ARMS; ++a) {
            exhaustive(a);
            for (unsigned i = 0; i < 3; ++i) differential(a, i);
        }
        search(PSL);
        search(A8);
        search(A12);
    }
    if (timing) speed();
    return 0;
}
