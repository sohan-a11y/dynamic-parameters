// 4-bit weights (AWQ) -> bf16, 64 at a time. q: [in][out/8] words with 8 weights each, z: the same for the zero points of each group, s: half-precision scales [groups][out]
#include <immintrin.h>
#include <cstdint>
#include <vector>
#include <cstring>
static inline void nib(const uint32_t* q, __m512i order, uint8_t* o) {          // 8 words -> 64 numbers from 0 to 15, in the order of the outputs
    __m256i x = _mm256_loadu_si256((const __m256i*)q); __m512i y = _mm512_cvtepu8_epi16(x);       // every byte in 16 bits
    __m512i lo = _mm512_and_si512(y, _mm512_set1_epi16(15)), hi = _mm512_slli_epi16(_mm512_srli_epi16(y, 4), 8); __m512i n = _mm512_or_si512(lo, hi); _mm512_storeu_si512(o, _mm512_permutexvar_epi8(order, n)); }
extern "C" void dec4(const uint32_t* q, const uint32_t* z, const uint16_t* s, int in, int out, int group, const uint8_t* P, uint16_t* dst) {
    uint8_t ord[64]; for (int c = 0; c < 8; c++) for (int k = 0; k < 8; k++) ord[8 * c + P[k]] = 8 * c + k; __m512i order = _mm512_loadu_si512(ord); int G = in / group;
#pragma omp parallel for schedule(static)
    for (int g = 0; g < G; g++) {
        std::vector<uint8_t> zz(out); std::vector<float> sc(out); for (int c = 0; c < out; c += 64) nib(z + (size_t)g * (out / 8) + c / 8, order, &zz[c]); for (int c = 0; c < out; c += 16) _mm512_storeu_ps(&sc[c], _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(s + (size_t)g * out + c)))); alignas(64) uint8_t n[64];
        for (int i = g * group; i < (g + 1) * group; i++) { const uint32_t* a = q + (size_t)i * (out / 8); uint16_t* d = dst + (size_t)i * out;
            for (int c = 0; c < out; c += 64) { nib(a + c / 8, order, n); __m512i v = _mm512_sub_epi8(_mm512_load_si512(n), _mm512_loadu_si512(&zz[c]));
                __m512 f0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(v, 0))), _mm512_loadu_ps(&sc[c])), f1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(v, 1))), _mm512_loadu_ps(&sc[c + 16])), f2 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(v, 2))), _mm512_loadu_ps(&sc[c + 32])), f3 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(v, 3))), _mm512_loadu_ps(&sc[c + 48]));
                _mm512_storeu_si512(d + c, (__m512i)_mm512_cvtne2ps_pbh(f1, f0)); _mm512_storeu_si512(d + c + 32, (__m512i)_mm512_cvtne2ps_pbh(f3, f2)); } } } }
