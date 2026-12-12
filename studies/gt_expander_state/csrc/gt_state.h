#ifndef HONE_GT_STATE_H
#define HONE_GT_STATE_H

#include <stdint.h>
#include <string.h>
#include "../tables.h"

/* HX03 and HX04 share the first 23 bytes. live is a little-endian mask
 * for the seven lags and nine hash slots. Only HX03 needs a separate mask
 * for the five mod-5 slots. HX04 freezes the first five stream bytes. */
typedef struct {
    uint8_t recent[7], latest[9], first[5], live[2];
} gt_slots;

typedef struct { gt_slots slots; uint8_t extra; } gt_state8;
typedef struct { gt_slots slots; uint8_t reserved; uint16_t extra; } gt_state16;
typedef struct { gt_slots slots; uint8_t reserved; uint32_t extra; } gt_state32;
_Static_assert(sizeof(gt_state8) == 24, "HX04 layout");
_Static_assert(sizeof(gt_state16) == 26, "16-bit layout");
_Static_assert(sizeof(gt_state32) == 28, "32-bit layout");

static inline void gt_write(gt_slots *s, uint8_t b, uint8_t *hx03_mask) {
    unsigned live = s->live[0] | ((unsigned)s->live[1] << 8);
    if (hx03_mask) {
        unsigned slot = b % 5;
        s->first[slot] = b;
        *hx03_mask |= 1u << slot;
    } else if (!(live & 16)) {
        unsigned i = 0;
        while (live & (1u << i)) ++i;
        s->first[i] = b;
    }
    memmove(s->recent + 1, s->recent, 6);
    s->recent[0] = b;
    unsigned k = (b ^ (b >> 4)) % 9;
    s->latest[k] = b;
    live = (live & ~127u) | (((live << 1) | 1u) & 127u) | (1u << (7 + k));
    s->live[0] = (uint8_t)live;
    s->live[1] = (uint8_t)(live >> 8);
}

/* Return floor(lexicographic rank / 2) for permutations of 4, 8 or 12
 * points. Each adjacent pair shares the first n-2 images and contains
 * exactly one even permutation. The final Lehmer digit is redundant.
 * Read the product directly, treating a null right factor as identity. */
static inline uint32_t gt_compose_rank(const uint8_t *p, const uint8_t *q, unsigned n) {
    uint32_t rank = 0;
    unsigned remaining = (1u << n) - 1;
    for (unsigned i = 0; i < n - 2; ++i) {
        unsigned bit = 1u << p[q ? q[i] : i];
        /* Count the unused smaller images with a 16-bit popcount. */
        unsigned count = remaining & (bit - 1);
        count -= (count >> 1) & 0x5555u;
        count = (count & 0x3333u) + ((count >> 2) & 0x3333u);
        count = (count + (count >> 4)) & 0x0f0fu;
        rank = rank * (n - i) + ((count + (count >> 8)) & 31u);
        remaining ^= bit;
    }
    return rank;
}

static inline uint32_t gt_rank(const uint8_t *p, unsigned n) {
    return gt_compose_rank(p, NULL, n);
}

/* Decode the even representative. Requires n in {4,8,12} and rank < n!/2. */
static inline void gt_unrank(uint32_t rank, unsigned n, uint8_t *p) {
    uint8_t digits[12], available[12];
    unsigned parity = 0;
    for (unsigned radix = 3; radix <= n; ++radix) {
        digits[n - radix] = (uint8_t)(rank % radix);
        parity ^= digits[n - radix];
        rank /= radix;
    }
    for (unsigned i = 0; i < n; ++i) available[i] = (uint8_t)i;
    for (unsigned i = 0; i < n - 2; ++i) {
        unsigned index = digits[i];
        p[i] = available[index];
        memmove(available + index, available + index + 1, n - i - 1 - index);
    }
    p[n - 2] = available[parity & 1u];
    p[n - 1] = available[1u - (parity & 1u)];
}

/* The positions holding values 0..3 form one of 70 four-subsets.
 * Record its index and the lexicographic ranks of both four-letter
 * orderings. A right action moves the subset and reorders each half
 * independently. Only even states are reachable, but indexing the
 * full 70 * 24 * 24 possibilities still fits in two bytes. */
enum { GT_A8_ORDER = 20160 };
typedef struct { uint16_t base; uint8_t lo, hi; } gt_action;
typedef struct {
    gt_action action[70][256];
    uint8_t mul[24][24], subset[256];
} gt_a8_table;

static inline unsigned gt_rank4(const uint8_t *p) {
    return gt_rank(p, 4) * 2 + (p[2] > p[3]);
}

static inline uint16_t gt_encode_a8(const gt_a8_table *table, const uint8_t *p) {
    uint8_t lo[4], hi[4];
    unsigned l = 0, h = 0, mask = 0;
    for (unsigned i = 0; i < 8; ++i) {
        if (p[i] < 4) {
            mask |= 1u << i;
            lo[l++] = p[i];
        } else {
            hi[h++] = (uint8_t)(p[i] - 4);
        }
    }
    return (uint16_t)(576 * table->subset[mask] + 24 * gt_rank4(lo) + gt_rank4(hi));
}

/* Initialize once, then share this read-only table across streams. */
static inline void gt_init_a8(gt_a8_table *table) {
    uint8_t perm[24][4], canonical[70][8];
    for (unsigned i = 0; i < 24; ++i) {
        uint8_t *p = perm[i];
        gt_unrank(i / 2, 4, p);
        if (gt_rank4(p) != i) {
            uint8_t tmp = p[2];
            p[2] = p[3];
            p[3] = tmp;
        }
    }
    for (unsigned i = 0; i < 24; ++i)
        for (unsigned j = 0; j < 24; ++j) {
            uint8_t p[4];
            for (unsigned k = 0; k < 4; ++k) p[k] = perm[i][perm[j][k]];
            table->mul[i][j] = (uint8_t)gt_rank4(p);
        }

    unsigned count = 0;
    for (unsigned mask = 0; mask < 256; ++mask) {
        uint8_t l = 0, h = 4, p[8];
        for (unsigned i = 0; i < 8; ++i) p[i] = (mask & (1u << i)) ? l++ : h++;
        if (l != 4) continue;
        table->subset[mask] = (uint8_t)count;
        memcpy(canonical[count++], p, 8);
    }
    for (unsigned i = 0; i < 70; ++i)
        for (unsigned b = 0; b < 256; ++b) {
            uint8_t p[8];
            for (unsigned j = 0; j < 8; ++j) p[j] = canonical[i][gt_a8[b][j]];
            unsigned code = gt_encode_a8(table, p);
            gt_action *t = &table->action[i][b];
            t->base = (uint16_t)(code - code % 576);
            t->lo = (uint8_t)(code / 24 % 24);
            t->hi = (uint8_t)(code % 24);
        }
}

/* Zero-initialize each stream. Code zero represents the identity. */
static inline void gt_advance_psl(gt_state8 *s, uint8_t b) {
    gt_write(&s->slots, b, NULL);
    s->extra = gt_psl[s->extra][b];
}

static inline void gt_advance_a8(gt_state16 *s, uint8_t b, const gt_a8_table *table) {
    gt_write(&s->slots, b, NULL);
    unsigned code = s->extra;
    const gt_action *t = &table->action[code / 576][b];
    s->extra = (uint16_t)(t->base + 24 * table->mul[code / 24 % 24][t->lo]
                        + table->mul[code % 24][t->hi]);
}

static inline void gt_advance_a12(gt_state32 *s, uint8_t b) {
    uint8_t p[12];
    gt_write(&s->slots, b, NULL);
    gt_unrank(s->extra, 12, p);
    s->extra = gt_compose_rank(p, gt_a12[b], 12);
}

#endif
