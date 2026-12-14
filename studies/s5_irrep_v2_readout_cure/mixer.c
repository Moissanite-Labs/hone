#include "bank.h"

/* Two-bank S5-routed lookup mixer and exact reverse-mode parameter accumulation. */
void mix(int n, int length, int d, int stationary, const int64_t *ids,
         const float *e, const float *g, float *restrict out, Banks *saved) {
    Banks b = {0};
    for (int i = 0; i < n; i++) {
        if (i % length == 0) {
            memset(&b, 0, sizeof b);
        }
        advance(&b, (unsigned)ids[i], stationary);
        saved[i] = b;
        for (int j = 0; j < 28; j++) {
            if (b.pt[j]) {
                const float *x = e + (int)b.val[j] * d;
                const float *y = g + gate_id(&b, j) * d;
                float *z = out + ((j >= 12) * n + i) * d;
                for (int k = 0; k < d; k++) {
                    z[k] += x[k] * y[k];
                }
            }
        }
    }
}

void grad(int n, int d, const float *e, const float *g, const float *dz,
          float *restrict de, float *restrict dg, const Banks *saved) {
    for (int i = 0; i < n; i++) {
        const Banks *b = saved + i;
        for (int j = 0; j < 28; j++) {
            if (b->pt[j]) {
                int off = (int)b->val[j] * d;
                int addr = gate_id(b, j) * d;
                const float *z = dz + ((j >= 12) * n + i) * d;
                for (int k = 0; k < d; k++) {
                    de[off + k] += z[k] * g[addr + k];
                    dg[addr + k] += z[k] * e[off + k];
                }
            }
        }
    }
}
