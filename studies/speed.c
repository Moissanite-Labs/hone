/* Paired wall and process timing, same bytes and complete logit reduction. */
#define _POSIX_C_SOURCE 200809L
#include "honex.h"
#include "controls/rope.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double elapsed(clockid_t id) {
    struct timespec t;
    if (clock_gettime(id, &t)) exit(2);
    return (double)t.tv_sec + (double)t.tv_nsec * 1.e-9;
}

static unsigned char *read_bytes(const char *path, size_t n) {
    FILE *f = fopen(path, "rb");
    unsigned char *p = malloc(n);
    if (!f || !p || fread(p, 1, n, f) != n || fgetc(f) != EOF || ferror(f) || fclose(f))
        exit(2);
    return p;
}

static void run(hx_model *m, int length, int trial, int baseline, int large) {
    hx_state s;
    hx_reset(&s);
    size_t size = baseline ? rope_state(length) : hx_scratch(m);
    void *state = calloc(size, 1);
    if (!state) exit(2);
    float logits[256];
    double digest = 0;
    for (int j=0; j<64; ++j) {
        if (baseline) rope_step(j, j, length, state, logits);
        else hx_step(m, &s, state, (uint8_t)j, logits);
    }
    double start = elapsed(CLOCK_MONOTONIC);
    double cpu = elapsed(CLOCK_PROCESS_CPUTIME_ID);
    for (int k=0; k<4096/length; ++k) {
        hx_reset(&s);
        for (int j=0; j<length; ++j) {
            uint8_t id = (uint8_t)(17*j+k);
            if (baseline) rope_step(id, j, length, state, logits);
            else hx_step(m, &s, state, id, logits);
            for (int v=0; v<256; ++v) digest += logits[v];
        }
    }
    cpu = elapsed(CLOCK_PROCESS_CPUTIME_ID) - cpu;
    double wall = elapsed(CLOCK_MONOTONIC) - start;
    printf("{\"model\":\"%s\",\"length\":%d,\"trial\":%d,\"tokens\":4096,"
           "\"wall_s\":%.9f,\"cpu_s\":%.9f,\"sum\":%.12g}\n",
           baseline ? "rope8" : (large ? "large" : "small"), length, trial, wall, cpu, digest);
    fflush(stdout);
    free(state);
}

int main(int argc, char **argv) {
    if (argc != 4) return 2;
    const size_t sizes[3] = {139456, 414352, RP_BYTES};
    unsigned char *data[3];
    hx_model models[2];
    for (int i=0; i<3; ++i) data[i] = read_bytes(argv[i+1], sizes[i]);
    for (int i=0; i<2; ++i) if (!hx_init(&models[i], data[i], sizes[i])) return 2;
    if (!rope_init(data[2], sizes[2])) return 2;
    const int lengths[3] = {128, 1024, 4096};
    for (int trial=0; trial<6; ++trial) {
        for (int j=0; j<3; ++j) {
            int length = lengths[(j+trial)%3];
            for (int k=0; k<3; ++k) {
                int idx = (k+trial)%3;
                run(&models[idx%2], length, trial, idx==2, idx==1);
            }
        }
    }
    for (int i=0; i<3; ++i) free(data[i]);
    return 0;
}
