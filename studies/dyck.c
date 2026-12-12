/* Route by nesting depth. Only Hone-X states retain bracket types.
 * Inputs are fixed-length words over 0,1 (opens), 2,3 (closes). For
 * each close the query encodes the key alone, never the closing type. */
#include "honex.h"
#include <stdio.h>
#include <stdlib.h>

enum { STREAMS=4, LENGTH=1024 };

static int trial(const hx_model *m, const uint8_t *word, void *scratch) {
    hx_state states[STREAMS];
    float logits[256];
    int depth = 0, valid = 1;
    for (int i=0; i<STREAMS; ++i) {
        hx_reset(&states[i]);
        for (int k=0; k<4; ++k) hx_step(m, &states[i], scratch, (uint8_t)k, logits);
    }
    for (int i=0; i<LENGTH; ++i) {
        int sym = word[i];
        if (sym > 3) return 0;
        if (sym < 2) {
            if (depth == 4*STREAMS) return 0;
            int writer = depth%4 + 5*sym;
            hx_step(m, &states[depth/4], scratch, (uint8_t)writer, logits);
            ++depth;
        } else {
            if (!depth) return 0;
            --depth;
            int query = 4 + 5*(depth%4);
            hx_step(m, &states[depth/4], scratch, (uint8_t)query, logits);
            int pred = logits[1] > logits[0];
            if (pred != sym-2) valid = 0;
            if (putchar(pred) == EOF) return 0;
        }
    }
    return !depth && putchar(valid) != EOF;
}

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    FILE *f = fopen(argv[1],"rb");
    if (!f) return 2;
    static uint8_t buf[414352];
    size_t n = fread(buf,1,sizeof buf,f);
    hx_model model;
    int ok = fgetc(f) == EOF && !ferror(f) && hx_init(&model,buf,n);
    fclose(f);
    if (!ok) return 2;
    void *scratch = malloc(hx_scratch(&model));
    if (!scratch) return 2;
    uint8_t word[LENGTH];
    while ((n=fread(word,1,LENGTH,stdin)) == LENGTH) {
        if (!trial(&model,word,scratch)) { free(scratch); return 1; }
    }
    free(scratch);
    return n || ferror(stdin) || fflush(stdout) || ferror(stdout);
}
