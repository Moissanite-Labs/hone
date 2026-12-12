#ifndef HONE_S5_BANK_H
#define HONE_S5_BANK_H
#include <stdint.h>
#include <string.h>

enum { RECENT = 7, NSLOT = 28, S1 = 12 };

typedef struct {
    uint8_t val[28];
    uint8_t pt[28];
} Banks;

/* pt = 0 denotes an empty slot; 1..5 track the S5-transported insertion marker. */
static inline void advance(Banks *b, unsigned t, int stationary) {
    for (int l = 0; l < 2; l++) {
        int start = l ? 12 : 0;
        int end = l ? 28 : 12;
        int a = 1 + (int)(l ? ((t >> 2) & 3U) : (t & 3U));
        if (!stationary) {
            for (int j = start; j < end; j++) {
                int p = b->pt[j];
                b->pt[j] = (uint8_t)(p + (p == a) - (p == a + 1));
            }
        }
        for (int j = start + 6; j > start; j--) {
            b->val[j] = b->val[j - 1];
            b->pt[j] = b->pt[j - 1];
        }
        int k = start + 7 + (int)(l ? ((t ^ (t >> 4)) % 9U) : (t % 5U));
        b->val[start] = b->val[k] = (uint8_t)t;
        b->pt[start] = b->pt[k] = (uint8_t)(1U + ((t >> (l ? 1U : 2U)) % 5U));
    }
}

/* Slots 0..4 respond to S5 wire state when bit 5 is set; slot 5 is an S5 singlet. */
static inline int gate_id(const Banks *b, int j) {
    return j * 6 + ((b->val[j] & 32U) ? (int)b->pt[j] - 1 : 5);
}

#endif
