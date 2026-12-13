/* GPTQ inner loop accelerator (optional; numpy fallback in
 * calibration_seedify.py). Same algorithm: static groups, lazy block
 * updates, Cholesky error feedback with upper factor U of H^{-1}.
 *
 * Build: cc -O3 -march=native -fopenmp -shared -fPIC gptq_accel.c -o libgptq_accel.so
 * The numpy path spends most of its time in small-K lazy matmuls and
 * per-column Python overhead; this loop is plain FMA over rows.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

void gptq_quantize_c(float *W, int out, int inn, const float *U,
                     const float *scale, const float *mn, int ng, int group,
                     float qmax, uint8_t *codes, float *Q) {
    const int block = 128;
    const int rowblock = 32;
    /* One parallel region per tensor over row-blocks (per-column
     * parallel regions spin-wait and burn CPU quota). Inside a
     * row-block, columns are outer so each U row is reused across
     * 32 weight rows from cache. */
#pragma omp parallel
    {
        float *err = (float *)malloc(sizeof(float) * (size_t)rowblock * block);
#pragma omp for schedule(static)
        for (int r0 = 0; r0 < out; r0 += rowblock) {
            int r1 = r0 + rowblock < out ? r0 + rowblock : out;
            int nr = r1 - r0;
            for (int b0 = 0; b0 < inn; b0 += block) {
                int b1 = b0 + block < inn ? b0 + block : inn;
                int bw = b1 - b0;
                for (int i = b0; i < b1; i++) {
                    int g = i / group;
                    float uii = U[(size_t)i * inn + i];
                    for (int r = r0; r < r1; r++) {
                        float sc = scale[(size_t)r * ng + g];
                        float m = mn[(size_t)r * ng + g];
                        float w = W[(size_t)r * inn + i];
                        float c = roundf((w - m) / sc);
                        if (c < 0.0f) c = 0.0f;
                        if (c > qmax) c = qmax;
                        float q = c * sc + m;
                        codes[(size_t)r * inn + i] = (uint8_t)c;
                        Q[(size_t)r * inn + i] = q;
                        err[(size_t)(r - r0) * bw + (i - b0)] = (w - q) / uii;
                    }
                    if (i + 1 < b1) {
                        const float *urow = U + (size_t)i * inn;
                        for (int r = r0; r < r1; r++) {
                            float e = err[(size_t)(r - r0) * bw + (i - b0)];
                            float *wrow = W + (size_t)r * inn;
                            for (int j = i + 1; j < b1; j++)
                                wrow[j] -= e * urow[j];
                        }
                    }
                }
                if (b1 < inn) {
                    for (int i = b0; i < b1; i++) {
                        const float *urow = U + (size_t)i * inn;
                        for (int r = r0; r < r1; r++) {
                            float e = err[(size_t)(r - r0) * bw + (i - b0)];
                            float *wrow = W + (size_t)r * inn;
                            for (int j = b1; j < inn; j++)
                                wrow[j] -= e * urow[j];
                        }
                    }
                }
            }
            (void)nr;
        }
        free(err);
    }
}
