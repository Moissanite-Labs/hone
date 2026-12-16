/* Paired CPU nanoseconds per byte, timing blocks of 4,096-byte streams. */
#define _POSIX_C_SOURCE 200809L
#include "bank.h"
#include "honex.h"
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { D=24, W=48, STRIDE=D+D*D/12+D*W/2, SPAN=4096, STREAMS=64, TRIALS=101 };
static uint8_t tokens[STREAMS][SPAN];
static uint64_t digest;

static uint8_t draw(void) {
    static uint32_t x = 17;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return (uint8_t)x;
}

/* Share one fixed synthetic payload. Only the routing version differs. */
static void init(hx_model models[2]) {
    static uint8_t data[16+680*D+2*STRIDE] = {'H','X','0','3',D,0,W,0,2,0,9,0,9};
    for (size_t j=16; j<sizeof data; ++j) data[j] = (uint8_t)(draw()%65-32);
    for (int i=0; i<2; ++i) {
        uint8_t *layer = data+16+424*D+i*STRIDE;
        for (int j=D; j<D+D*D/12; ++j) {
            unsigned v = 0;
            for (int k=0; k<4; ++k) v = 4*v + draw()%3;
            layer[j] = (uint8_t)v;
        }
        for (int j=D+D*D/12; j<STRIDE; ++j) layer[j] = draw();
    }
    for (int i=0; i<2; ++i) {
        static uint8_t checkpoint[2][sizeof data];
        memcpy(checkpoint[i], data, sizeof data);
        checkpoint[i][3] = (uint8_t)('3'+i);
        if (!hx_init(&models[i], checkpoint[i], sizeof data)) exit(2);
    }
}

static double now(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t)) exit(2);
    return 1e9*t.tv_sec + t.tv_nsec;
}

static void consume(const void *data, size_t n) {
    const unsigned char *p = data;
    for (size_t i=0; i<n; ++i) digest = 31*digest + p[i];
}

static double measure(const hx_model *m, int full) {
    Banks old[STREAMS] = {0};
    hx_state s[STREAMS] = {0};
    uint8_t scratch[D+W];
    float logits[256];
    double start = now();
    if (full) {
        for (int j=0; j<SPAN; ++j) hx_step(m, s, scratch, tokens[0][j], logits);
    } else if (m->persistent) {
        for (int i=0; i<STREAMS; ++i)
            for (int j=0; j<SPAN; ++j) hx_advance(&s[i], tokens[i][j], 1);
    } else {
        for (int i=0; i<STREAMS; ++i)
            for (int j=0; j<SPAN; ++j) advance(&old[i], tokens[i][j], 1);
    }
    double elapsed = now()-start;
    if (full) consume(logits, sizeof logits);
    if (full || m->persistent) consume(s, full ? sizeof *s : sizeof s);
    else consume(old, sizeof old);
    return elapsed / (full ? SPAN : STREAMS*SPAN);
}

static int compare(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x>y)-(x<y);
}

int main(void) {
    hx_model models[2];
    init(models);
    double samples[2][2][TRIALS];
    for (int trial=0; trial<TRIALS+6; ++trial) {
        for (int i=0; i<STREAMS; ++i)
            for (int j=0; j<SPAN; ++j) tokens[i][j] = draw();
        for (int full=0; full<2; ++full) {
            for (int j=0; j<2; ++j) {
                int version = (trial+j)%2;
                double ns = measure(&models[version], full);
                if (trial>=6) samples[full][version][trial-6] = ns;
            }
        }
    }
    puts("operation quantile HX03_ns HX04_ns overhead_pct");
    for (int full=0; full<2; ++full) {
        for (int i=0; i<2; ++i) qsort(samples[full][i], TRIALS, sizeof(double), compare);
        for (int q=50; q<=95; q+=45) {
            int k = (TRIALS*q-1)/100;
            double a = samples[full][0][k], b = samples[full][1][k];
            printf("%s p%d %.4f %.4f %+.2f\n", full ? "decode" : "advance", q, a, b,
                   100*(b/a-1));
        }
    }
    printf("digest %016" PRIx64 "\n", digest);
    return 0;
}
