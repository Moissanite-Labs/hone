#ifndef HONEX_STATE_H
#define HONEX_STATE_H

#include <stdint.h>
#include <string.h>

/* live marks the seven recent and nine hashed slots, least significant byte
 * first. HX03 uses extra for the five mod-5 occupancy bits. HX04 uses it
 * for the running sum and shares the first five recent occupancy bits. */
typedef struct {
    uint8_t recent[7], latest[9], first[5], live[2], extra;
} hx_state;
_Static_assert(sizeof(hx_state) == 24, "Hone-X stream state must be 24 bytes");

static inline unsigned hx_live(const hx_state *s) {
    return s->live[0] | ((unsigned)s->live[1] << 8);
}

static inline void hx_advance(hx_state *s, uint8_t token, int persistent) {
    unsigned live = hx_live(s);
    if (persistent) {
        /* A prefix slot is written only on the corresponding 0 -> 1 edge. */
        if (!(live & 16u)) {
            unsigned i = 0;
            while (live & (1u << i)) ++i;
            s->first[i] = token;
        }
        s->extra = (uint8_t)(s->extra + token);
    } else {
        unsigned i = token % 5;
        s->first[i] = token;
        s->extra |= 1u << i;
    }
    memmove(s->recent + 1, s->recent, 6);
    s->recent[0] = token;
    unsigned k = (token ^ (token >> 4)) % 9;
    s->latest[k] = token;
    unsigned recent = ((live << 1) | 1u) & 127u;
    live = (live & ~127u) | recent | (1u << (7 + k));
    s->live[0] = (uint8_t)live;
    s->live[1] = (uint8_t)(live >> 8);
}

#endif
