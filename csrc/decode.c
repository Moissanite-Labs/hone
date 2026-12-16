/* Raw bytes on stdin, native float32 logits on stdout. */
#include "honex.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <errno.h>

static int decode(hx_model *model, int span, int repetitions) {
    hx_state state;
    hx_reset(&state);
    void *scratch = malloc(hx_scratch(model));
    if (!scratch) return 1;
    float y[256];
    if (span) {
        for (int i=0; i<64; ++i) hx_step(model, &state, scratch, (uint8_t)i, y);
        double sum = 0;
        clock_t start = clock();
        for (int r=0; r<repetitions; ++r) {
            hx_reset(&state);
            for (int j=0; j<span; ++j) {
                hx_step(model, &state, scratch, (uint8_t)(j*17+r), y);
                for (int k=0; k<256; ++k) sum += y[k];
            }
        }
        double t = (double)(clock()-start)/CLOCKS_PER_SEC;
        if (t <= 0) { free(scratch); return 1; }
        printf("{\"tokens\":%d,\"cpu_seconds\":%.9f,\"sum\":%.9f,"
               "\"state\":%zu,\"scratch\":%zu}\n", span*repetitions, t, sum,
               sizeof state, hx_scratch(model));
    } else {
        int c;
        while ((c = getchar()) != EOF) {
            hx_step(model, &state, scratch, (uint8_t)c, y);
            if (fwrite(y, sizeof(float), 256, stdout) != 256) break;
        }
    }
    free(scratch);
    return ferror(stdin) || fflush(stdout) || ferror(stdout);
}

static int count(const char *s) {
    char *end;
    errno = 0;
    long n = strtol(s, &end, 10);
    if (errno || *end || n < 1 || n > 1000000) return 0;
    return (int)n;
}

int main(int argc, char **argv) {
    int length = argc == 4 ? count(argv[2]) : 0;
    int reps = argc == 4 ? count(argv[3]) : 0;
    if (argc != 2 && !(argc == 4 && length && reps && reps <= 1000000000/length)) {
        fputs("usage: decode weights.hx [length repetitions]\n", stderr);
        return 2;
    }
    FILE *fp = fopen(argv[1], "rb");
    if (!fp) { perror("open checkpoint"); return 1; }
    long n = fseek(fp, 0, SEEK_END) ? -1 : ftell(fp);
    if (n < 16 || n > 512*1024*1024 || fseek(fp, 0, SEEK_SET)) {
        fclose(fp);
        return 1;
    }
    void *data = malloc((size_t)n);
    hx_model model;
    int valid = data && fread(data, 1, (size_t)n, fp) == (size_t)n &&
                hx_init(&model, data, (size_t)n);
    fclose(fp);
    int result = valid ? decode(&model, length, reps) : 1;
    if (!valid) fputs("invalid checkpoint\n", stderr);
    free(data);
    return result;
}
