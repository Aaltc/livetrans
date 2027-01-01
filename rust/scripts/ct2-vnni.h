#pragma once
#include <cstdint>
#include <cstdlib>
#include <immintrin.h>
#include <intrin.h>

namespace livetrans {
// Called only inside Ruy's existing AVX2/FMA dispatch (including OS AVX support).
inline bool has_avx_vnni() {
    static const bool supported = [] {
        int regs[4]{};
        __cpuidex(regs, 7, 0);
        if (regs[0] < 1) return false;
        __cpuidex(regs, 7, 1);
        return (regs[0] & (1 << 4)) && !std::getenv("LIVETRANS_DISABLE_VNNI");
    }();
    return supported;
}

// Ruy packs four consecutive signed bytes per row/column. VPDPBUSD
// multiplies unsigned by signed. Shift RHS by 128, then subtract the
// same row correction from each column. Non-saturating i32 throughout.
// Keep the VEX instructions out of the fallback path even under LTCG.
__declspec(noinline) inline void dot8x8(const std::int8_t* lhs, const void* rhs, int depth,
    __m256i& c0, __m256i& c1, __m256i& c2, __m256i& c3,
    __m256i& c4, __m256i& c5, __m256i& c6, __m256i& c7) {
    const auto* b = static_cast<const int*>(rhs);
    const auto offset = _mm256_set1_epi8(-128);
    auto fix = _mm256_setzero_si256();
    __m256i a0=c0, a1=c1, a2=c2, a3=c3, a4=c4, a5=c5, a6=c6, a7=c7;
    for (int k = 0; k < depth; k += 4, lhs += 32, b += 8) {
        const auto a = _mm256_load_si256(reinterpret_cast<const __m256i*>(lhs));
        fix = _mm256_dpbusd_avx_epi32(fix, offset, a);
#define LIVETRANS_DOT(i) a##i = _mm256_dpbusd_avx_epi32(a##i, _mm256_xor_si256(offset, _mm256_set1_epi32(b[i])), a)
        LIVETRANS_DOT(0); LIVETRANS_DOT(1); LIVETRANS_DOT(2); LIVETRANS_DOT(3);
        LIVETRANS_DOT(4); LIVETRANS_DOT(5); LIVETRANS_DOT(6); LIVETRANS_DOT(7);
#undef LIVETRANS_DOT
    }
    c0 = _mm256_sub_epi32(a0, fix); c1 = _mm256_sub_epi32(a1, fix);
    c2 = _mm256_sub_epi32(a2, fix); c3 = _mm256_sub_epi32(a3, fix);
    c4 = _mm256_sub_epi32(a4, fix); c5 = _mm256_sub_epi32(a5, fix);
    c6 = _mm256_sub_epi32(a6, fix); c7 = _mm256_sub_epi32(a7, fix);
}
}  // namespace livetrans
