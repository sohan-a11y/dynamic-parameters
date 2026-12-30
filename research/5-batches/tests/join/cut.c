// cut a normal model's layer down to the chosen neurons: rows of gate and up are copied as they are, columns of down are re-packed
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <immintrin.h>
static float h2f(uint16_t h) { return _cvtsh_ss(h); }
void rows(const uint8_t * src, long z, const int32_t * id, long n, uint8_t * dst) {
#pragma omp parallel for
    for (long i = 0; i < n; i++) memcpy(dst + i * z, src + (long) id[i] * z, z); }
// Q4_0 in; Q8_0 (kind 8) or Q4_0 (kind 4) out. n is a multiple of 32
void cols(const uint8_t * src, long nrow, long full, const int32_t * id, long n, int kind, int plus, uint8_t * dst) {      // plus: the source is Q4_1, which also stores an offset
    long H = plus ? 4 : 2, Z = 16 + H, z = full / 32 * Z, o = n / 32 * (kind == 8 ? 34 : 18);
#pragma omp parallel for
    for (long r = 0; r < nrow; r++) { const uint8_t * s = src + r * z; uint8_t * d = dst + r * o;
        for (long b = 0; b < n / 32; b++) { float x[32], m = 0, mx = 0;
            for (int k = 0; k < 32; k++) { int c = id[b * 32 + k]; const uint8_t * q = s + (c >> 5) * Z; int u = c & 31; uint8_t v = q[H + (u & 15)]; int w = u < 16 ? v & 15 : v >> 4; float st = h2f(*(const uint16_t *) q); x[k] = plus ? st * w + h2f(*(const uint16_t *) (q + 2)) : st * (w - 8); if (fabsf(x[k]) > m) { m = fabsf(x[k]); mx = x[k]; } }
            if (kind == 8) { float st = m / 127, iv = st ? 1 / st : 0; *(uint16_t *) d = _cvtss_sh(st, 0); for (int k = 0; k < 32; k++) ((int8_t *) d)[2 + k] = (int8_t) roundf(x[k] * iv); d += 34; }
            else { float best = 1e30f, bs = 0; for (int t = 0; t < 12; t++) { float st = mx / -8 * (1 - .035f * t), iv = st ? 1 / st : 0, e = 0; for (int k = 0; k < 32; k++) { int v = (int) (x[k] * iv + 8.5f); v = v < 0 ? 0 : v > 15 ? 15 : v; float y = (v - 8) * st - x[k]; e += y * y; } if (e < best) { best = e; bs = st; } }
                float iv = bs ? 1 / bs : 0; *(uint16_t *) d = _cvtss_sh(bs, 0); for (int k = 0; k < 16; k++) { int a = (int) (x[k] * iv + 8.5f), e = (int) (x[k + 16] * iv + 8.5f); a = a < 0 ? 0 : a > 15 ? 15 : a; e = e < 0 ? 0 : e > 15 ? 15 : e; d[2 + k] = a | e << 4; } d += 18; } } } }
