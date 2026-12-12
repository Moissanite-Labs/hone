#ifndef HONEX_H
#define HONEX_H

#include <stdint.h>
#include <stddef.h>
#include "bank.h"

/* A view. The caller owns the immutable backing bytes for its entire lifetime. */
typedef struct {
    const uint8_t *payload;
    int d, width, depth, up, down;
} hx_model;

typedef struct {
    Banks banks;
} hx_state;

/* Returns zero on malformed input. Initialise once before sharing across streams. */
int hx_init(hx_model *model, const void *data, size_t bytes);
void hx_reset(hx_state *state);
/* One scratch buffer per concurrent call. No alignment requirement. */
size_t hx_scratch(const hx_model *model);
void hx_step(const hx_model *model, hx_state *state, void *scratch,
             uint8_t token, float logits[256]);

#endif
