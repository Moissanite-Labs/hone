#include "bank.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

void mix(int n, int length, int d, int stationary, const int64_t *ids,
         const float *e, const float *g, float *restrict out, Banks *saved);
void grad(int n, int d, const float *e, const float *g, const float *dz,
          float *restrict de, float *restrict dg, const Banks *saved);

int main(void) {
    enum { T = 32, D = 8 };
    int64_t ids[T];
    float e[256 * D], g[28 * 6 * D], out[2 * T * D], dz[2 * T * D];
    float de[256 * D], dg[28 * 6 * D];
    Banks saved[T];

    for (int i = 0; i < T; i++) {
        ids[i] = (int64_t)((i * 73 + 19) & 255);
    }
    for (int i = 0; i < 256 * D; i++) {
        e[i] = 0.01f * (float)((i % 29) - 14);
        de[i] = 0.0f;
    }
    for (int i = 0; i < 28 * 6 * D; i++) {
        g[i] = 0.02f * (float)((i % 23) - 11);
        dg[i] = 0.0f;
    }
    for (int i = 0; i < 2 * T * D; i++) {
        out[i] = 0.0f;
        dz[i] = 0.05f * (float)((i % 17) - 8);
    }

    mix(T, T, D, 0, ids, e, g, out, saved);
    grad(T, D, e, g, dz, de, dg, saved);

    /* Verify exact bilinear identity <dz, out> == <de, e> == <dg, g> and singlet slot 5 routing. */
    double lhs = 0.0, rhs_e = 0.0, rhs_g = 0.0;
    for (int i = 0; i < 2 * T * D; i++) lhs += (double)dz[i] * (double)out[i];
    for (int i = 0; i < 256 * D; i++) rhs_e += (double)de[i] * (double)e[i];
    for (int i = 0; i < 28 * 6 * D; i++) rhs_g += (double)dg[i] * (double)g[i];

    if (fabs(lhs - rhs_e) > 1e-4 || fabs(lhs - rhs_g) > 1e-4) {
        fprintf(stderr, "adjoint mismatch: lhs=%.8f rhs_e=%.8f rhs_g=%.8f\n", lhs, rhs_e, rhs_g);
        return 1;
    }

    for (int stationary = 0; stationary <= 1; stationary++) {
        for (int len = 1; len <= 7; len++) {
            float short_out[2 * 7 * D];
            float short_de[256 * D], short_dg[28 * 6 * D];
            Banks short_saved[7];
            for (int i = 0; i < 2 * len * D; i++) short_out[i] = 0.0f;
            for (int i = 0; i < 256 * D; i++) short_de[i] = 0.0f;
            for (int i = 0; i < 28 * 6 * D; i++) short_dg[i] = 0.0f;
            mix(len, len, D, stationary, ids, e, g, short_out, short_saved);
            grad(len, D, e, g, dz, short_de, short_dg, short_saved);
            double s_lhs = 0.0, s_re = 0.0, s_rg = 0.0;
            for (int i = 0; i < 2 * len * D; i++) s_lhs += (double)dz[i] * (double)short_out[i];
            for (int i = 0; i < 256 * D; i++) s_re += (double)short_de[i] * (double)e[i];
            for (int i = 0; i < 28 * 6 * D; i++) s_rg += (double)short_dg[i] * (double)g[i];
            if (fabs(s_lhs - s_re) > 1e-4 || fabs(s_lhs - s_rg) > 1e-4) {
                fprintf(stderr, "short-length adjoint mismatch len=%d stat=%d\n", len, stationary);
                return 1;
            }
        }
    }

    Banks b = {0};
    advance(&b, 10U, 0); /* 10 & 32 == 0 -> bit 5 clear -> gate slot must be j*6 + 5 */
    if (gate_id(&b, 0) != 5) {
        fprintf(stderr, "expected bit5-clear singlet gate 5, got %d\n", gate_id(&b, 0));
        return 1;
    }
    printf("MIXER_C11_OK adjoint=%.6f\n", lhs);
    return 0;
}
