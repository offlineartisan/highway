#pragma once

// Self-contained C++17 AVX2+FMA backport of the 2x-unrolled `highway_exp_f32`,
// `highway_exp2_f32`, `highway_tanh_f32`, and fused `highway_softmax_f32`
// kernels from `rattle_opt/src/lib.rt`.
//
// IMPORTANT: Rattle formal proofs cover ONLY `rattle_opt/src/lib.rt`, NOT this
// C++ backport. This header is provided as a drop-in C++17 reference/backport
// implementing the same algorithm, constants, and 2x-unrolled AVX2+FMA structure.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <limits>

namespace highway_backport {

namespace detail {

// Binary32 exp constants (Estrin degree-5 on [-ln(2)/2, ln(2)/2]).
inline constexpr float INV_LN2    = 1.4426950408889634f;
inline constexpr float LN2_F32    = 0.6931471805599453f;
inline constexpr float NEG_LN2_HI = -0.693145751953125f;
inline constexpr float NEG_LN2_LO = -1.428606765330187e-6f;
inline constexpr float EXP_C0     = 0.5f;
inline constexpr float EXP_C1     = 0.1666666716337204f;
inline constexpr float EXP_C2     = 0.041666485369205475f;
inline constexpr float EXP_C3     = 0.008333360776305199f;
inline constexpr float EXP_C4     = 0.0013930435525253415f;
inline constexpr float EXP_C5     = 0.00019852761761285365f;

inline constexpr float   MAGIC_F32 = 12582912.0f;
inline constexpr int32_t MAGIC_I32 = 0x4b400000;

inline float pow2i_f32(int32_t e) {
    uint32_t bits = static_cast<uint32_t>(e + 127) << 23;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline __m256 pow2i_f32x8(__m256i e) {
    __m256i biased = _mm256_add_epi32(e, _mm256_set1_epi32(127));
    __m256i bits = _mm256_slli_epi32(biased, 23);
    return _mm256_castsi256_ps(bits);
}

inline float cw_reduce_fma32(float x, float q) {
    float t = std::fmaf(q, NEG_LN2_HI, x);
    return std::fmaf(q, NEG_LN2_LO, t);
}

inline __m256 cw_reduce_fma_f32x8(__m256 x, __m256 q) {
    __m256 t = _mm256_fmadd_ps(q, _mm256_set1_ps(NEG_LN2_HI), x);
    return _mm256_fmadd_ps(q, _mm256_set1_ps(NEG_LN2_LO), t);
}

inline float exp_estrin5_fma32(float r) {
    float r2 = r * r;
    float r4 = r2 * r2;
    float p01 = 1.0f + r;
    float p23 = std::fmaf(EXP_C1, r, EXP_C0);
    float p45 = std::fmaf(EXP_C3, r, EXP_C2);
    float p67 = std::fmaf(EXP_C5, r, EXP_C4);
    float p03 = std::fmaf(p23, r2, p01);
    float p47 = std::fmaf(p67, r2, p45);
    return std::fmaf(p47, r4, p03);
}

inline __m256 exp_estrin5_fma_f32x8(__m256 r) {
    __m256 r2 = _mm256_mul_ps(r, r);
    __m256 r4 = _mm256_mul_ps(r2, r2);
    __m256 p01 = _mm256_add_ps(_mm256_set1_ps(1.0f), r);
    __m256 p23 = _mm256_fmadd_ps(_mm256_set1_ps(EXP_C1), r, _mm256_set1_ps(EXP_C0));
    __m256 p45 = _mm256_fmadd_ps(_mm256_set1_ps(EXP_C3), r, _mm256_set1_ps(EXP_C2));
    __m256 p67 = _mm256_fmadd_ps(_mm256_set1_ps(EXP_C5), r, _mm256_set1_ps(EXP_C4));
    __m256 p03 = _mm256_fmadd_ps(p23, r2, p01);
    __m256 p47 = _mm256_fmadd_ps(p67, r2, p45);
    return _mm256_fmadd_ps(p47, r4, p03);
}

inline float tanh_rational32(float em1) {
    return em1 / (em1 + 2.0f);
}

inline __m256 tanh_rational_f32x8(__m256 em1) {
    return _mm256_div_ps(em1, _mm256_add_ps(em1, _mm256_set1_ps(2.0f)));
}

inline float highway_exp_scalar(float x) {
    if (x < -104.0f) {
        return 0.0f;
    }
    if (x > 88.7f) {
        return std::numeric_limits<float>::infinity();
    }
    float q = std::nearbyintf(x * INV_LN2);
    float r = cw_reduce_fma32(x, q);
    float p = exp_estrin5_fma32(r);
    int32_t qi = static_cast<int32_t>(q);
    int32_t e1 = qi >> 1;
    int32_t e2 = qi - e1;
    return (p * pow2i_f32(e1)) * pow2i_f32(e2);
}

inline __m256 highway_exp_f32x8(__m256 x) {
    const __m256 lo = _mm256_set1_ps(-104.0f);
    const __m256 hi = _mm256_set1_ps(88.7f);
    const __m256 magic_f = _mm256_set1_ps(MAGIC_F32);
    __m256 xc = _mm256_min_ps(_mm256_max_ps(x, lo), hi);
    __m256 q_magic = _mm256_fmadd_ps(xc, _mm256_set1_ps(INV_LN2), magic_f);
    __m256 q = _mm256_sub_ps(q_magic, magic_f);
    __m256i qi = _mm256_sub_epi32(_mm256_castps_si256(q_magic), _mm256_set1_epi32(MAGIC_I32));
    __m256 r = cw_reduce_fma_f32x8(xc, q);
    __m256 p = exp_estrin5_fma_f32x8(r);
    __m256i e1 = _mm256_srai_epi32(qi, 1);
    __m256i e2 = _mm256_sub_epi32(qi, e1);
    __m256 y = _mm256_mul_ps(_mm256_mul_ps(p, pow2i_f32x8(e1)), pow2i_f32x8(e2));
    __m256 under = _mm256_cmp_ps(x, lo, _CMP_LT_OQ);
    __m256 over = _mm256_cmp_ps(x, hi, _CMP_GT_OQ);
    __m256 y0 = _mm256_blendv_ps(y, _mm256_setzero_ps(), under);
    __m256 res = _mm256_blendv_ps(y0, _mm256_set1_ps(std::numeric_limits<float>::infinity()), over);
    return _mm256_blendv_ps(res, x, _mm256_cmp_ps(x, x, _CMP_UNORD_Q));
}

inline float highway_exp2_scalar(float x) {
    if (x < -150.0f) {
        return 0.0f;
    }
    if (x >= 128.0f) {
        return std::numeric_limits<float>::infinity();
    }
    float q = std::nearbyintf(x);
    float r = (x - q) * LN2_F32;
    float p = exp_estrin5_fma32(r);
    int32_t qi = static_cast<int32_t>(q);
    int32_t e1 = qi >> 1;
    int32_t e2 = qi - e1;
    return (p * pow2i_f32(e1)) * pow2i_f32(e2);
}

inline __m256 highway_exp2_f32x8(__m256 x) {
    const __m256 lo = _mm256_set1_ps(-150.0f);
    const __m256 hi = _mm256_set1_ps(128.0f);
    const __m256 magic_f = _mm256_set1_ps(MAGIC_F32);
    __m256 xc = _mm256_min_ps(_mm256_max_ps(x, lo), hi);
    __m256 q_magic = _mm256_add_ps(xc, magic_f);
    __m256 q = _mm256_sub_ps(q_magic, magic_f);
    __m256i qi = _mm256_sub_epi32(_mm256_castps_si256(q_magic), _mm256_set1_epi32(MAGIC_I32));
    __m256 r = _mm256_mul_ps(_mm256_sub_ps(xc, q), _mm256_set1_ps(LN2_F32));
    __m256 p = exp_estrin5_fma_f32x8(r);
    __m256i e1 = _mm256_srai_epi32(qi, 1);
    __m256i e2 = _mm256_sub_epi32(qi, e1);
    __m256 y = _mm256_mul_ps(_mm256_mul_ps(p, pow2i_f32x8(e1)), pow2i_f32x8(e2));
    __m256 under = _mm256_cmp_ps(x, lo, _CMP_LT_OQ);
    __m256 over = _mm256_cmp_ps(x, hi, _CMP_GE_OQ);
    __m256 y0 = _mm256_blendv_ps(y, _mm256_setzero_ps(), under);
    __m256 res = _mm256_blendv_ps(y0, _mm256_set1_ps(std::numeric_limits<float>::infinity()), over);
    return _mm256_blendv_ps(res, x, _mm256_cmp_ps(x, x, _CMP_UNORD_Q));
}

inline float highway_tanh_scalar(float x) {
    if (std::isnan(x)) {
        return x;
    }
    float ax = std::fabs(x);
    float xc = (ax < 9.5f) ? ax : 9.5f;
    float t = xc + xc;
    float q = std::nearbyintf(t * INV_LN2);
    float r = cw_reduce_fma32(t, q);
    float r2 = r * r;
    float r4 = r2 * r2;
    float q0 = std::fmaf(r, EXP_C1, EXP_C0);
    float q1 = std::fmaf(r, EXP_C3, EXP_C2);
    float q2 = std::fmaf(r, EXP_C5, EXP_C4);
    float p = std::fmaf(r4, q2, std::fmaf(r2, q1, q0));
    float y = std::fmaf(r2, p, r);
    int32_t qi = static_cast<int32_t>(q);
    float pow2q = pow2i_f32(qi);
    float em1 = std::fmaf(y, pow2q, pow2q - 1.0f);
    float z = tanh_rational32(em1);
    return std::copysignf(z, x);
}

inline __m256 highway_tanh_f32x8(__m256 x) {
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256 sign = _mm256_and_ps(x, sign_mask);
    const __m256 ax = _mm256_andnot_ps(sign_mask, x);
    const __m256 xc = _mm256_min_ps(ax, _mm256_set1_ps(9.5f));
    const __m256 t = _mm256_add_ps(xc, xc);
    const __m256 magic_f = _mm256_set1_ps(MAGIC_F32);
    const __m256 q_magic = _mm256_fmadd_ps(t, _mm256_set1_ps(INV_LN2), magic_f);
    const __m256 q = _mm256_sub_ps(q_magic, magic_f);
    const __m256i qi = _mm256_sub_epi32(_mm256_castps_si256(q_magic), _mm256_set1_epi32(MAGIC_I32));
    const __m256 pow2q = pow2i_f32x8(qi);
    const __m256 r = cw_reduce_fma_f32x8(t, q);
    const __m256 r2 = _mm256_mul_ps(r, r);
    const __m256 r4 = _mm256_mul_ps(r2, r2);
    const __m256 q0 = _mm256_fmadd_ps(r, _mm256_set1_ps(EXP_C1), _mm256_set1_ps(EXP_C0));
    const __m256 q1 = _mm256_fmadd_ps(r, _mm256_set1_ps(EXP_C3), _mm256_set1_ps(EXP_C2));
    const __m256 q2 = _mm256_fmadd_ps(r, _mm256_set1_ps(EXP_C5), _mm256_set1_ps(EXP_C4));
    const __m256 p = _mm256_fmadd_ps(r4, q2, _mm256_fmadd_ps(r2, q1, q0));
    const __m256 y = _mm256_fmadd_ps(r2, p, r);
    const __m256 em1 = _mm256_fmadd_ps(y, pow2q, _mm256_sub_ps(pow2q, _mm256_set1_ps(1.0f)));
    __m256 z = tanh_rational_f32x8(em1);
    z = _mm256_blendv_ps(z, x, _mm256_cmp_ps(x, x, _CMP_UNORD_Q));
    return _mm256_or_ps(z, sign);
}

inline float hmax_f32x8(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 m4 = _mm_max_ps(lo, hi);
    __m128 m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    __m128 m1 = _mm_max_ss(m2, _mm_shuffle_ps(m2, m2, 0x55));
    return _mm_cvtss_f32(m1);
}

inline float hsum_f32x8(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s4 = _mm_add_ps(lo, hi);
    __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 0x55));
    return _mm_cvtss_f32(s1);
}

}  // namespace detail

inline void highway_exp_f32(const float* __restrict__ inp,
                            float* __restrict__ out,
                            std::size_t n) {
    std::size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 v0 = _mm256_loadu_ps(inp + i);
        __m256 v1 = _mm256_loadu_ps(inp + i + 8);
        __m256 y0 = detail::highway_exp_f32x8(v0);
        __m256 y1 = detail::highway_exp_f32x8(v1);
        _mm256_storeu_ps(out + i, y0);
        _mm256_storeu_ps(out + i + 8, y1);
    }
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(inp + i);
        __m256 y = detail::highway_exp_f32x8(v);
        _mm256_storeu_ps(out + i, y);
    }
    for (; i < n; ++i) {
        out[i] = detail::highway_exp_scalar(inp[i]);
    }
}

inline void highway_exp2_f32(const float* __restrict__ inp,
                             float* __restrict__ out,
                             std::size_t n) {
    std::size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 v0 = _mm256_loadu_ps(inp + i);
        __m256 v1 = _mm256_loadu_ps(inp + i + 8);
        __m256 y0 = detail::highway_exp2_f32x8(v0);
        __m256 y1 = detail::highway_exp2_f32x8(v1);
        _mm256_storeu_ps(out + i, y0);
        _mm256_storeu_ps(out + i + 8, y1);
    }
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(inp + i);
        __m256 y = detail::highway_exp2_f32x8(v);
        _mm256_storeu_ps(out + i, y);
    }
    for (; i < n; ++i) {
        out[i] = detail::highway_exp2_scalar(inp[i]);
    }
}

inline void highway_tanh_f32(const float* __restrict__ inp,
                             float* __restrict__ out,
                             std::size_t n) {
    std::size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 v0 = _mm256_loadu_ps(inp + i);
        __m256 v1 = _mm256_loadu_ps(inp + i + 8);
        __m256 y0 = detail::highway_tanh_f32x8(v0);
        __m256 y1 = detail::highway_tanh_f32x8(v1);
        _mm256_storeu_ps(out + i, y0);
        _mm256_storeu_ps(out + i + 8, y1);
    }
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(inp + i);
        __m256 y = detail::highway_tanh_f32x8(v);
        _mm256_storeu_ps(out + i, y);
    }
    for (; i < n; ++i) {
        out[i] = detail::highway_tanh_scalar(inp[i]);
    }
}

inline void highway_softmax_f32(const float* __restrict__ inp,
                                float* __restrict__ out,
                                std::size_t n) {
    if (n == 0) {
        return;
    }

    // Pass 1: 2x-unrolled max reduction.
    __m256 m0 = _mm256_set1_ps(-std::numeric_limits<float>::infinity());
    __m256 m1 = _mm256_set1_ps(-std::numeric_limits<float>::infinity());
    std::size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 v0 = _mm256_loadu_ps(inp + i);
        __m256 v1 = _mm256_loadu_ps(inp + i + 8);
        m0 = _mm256_max_ps(m0, v0);
        m1 = _mm256_max_ps(m1, v1);
    }
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(inp + i);
        m0 = _mm256_max_ps(m0, v);
    }
    float max_val = detail::hmax_f32x8(_mm256_max_ps(m0, m1));
    for (; i < n; ++i) {
        if (inp[i] > max_val) {
            max_val = inp[i];
        }
    }

    // Pass 2: fused exp(x - max) + 2x-unrolled sum accumulation.
    const __m256 vmax = _mm256_set1_ps(max_val);
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 v0 = _mm256_loadu_ps(inp + i);
        __m256 v1 = _mm256_loadu_ps(inp + i + 8);
        __m256 y0 = detail::highway_exp_f32x8(_mm256_sub_ps(v0, vmax));
        __m256 y1 = detail::highway_exp_f32x8(_mm256_sub_ps(v1, vmax));
        _mm256_storeu_ps(out + i, y0);
        _mm256_storeu_ps(out + i + 8, y1);
        s0 = _mm256_add_ps(s0, y0);
        s1 = _mm256_add_ps(s1, y1);
    }
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(inp + i);
        __m256 y = detail::highway_exp_f32x8(_mm256_sub_ps(v, vmax));
        _mm256_storeu_ps(out + i, y);
        s0 = _mm256_add_ps(s0, y);
    }
    float sum = detail::hsum_f32x8(_mm256_add_ps(s0, s1));
    for (; i < n; ++i) {
        float y = detail::highway_exp_scalar(inp[i] - max_val);
        out[i] = y;
        sum += y;
    }

    // Pass 3: 2x-unrolled normalization.
    const float inv = 1.0f / sum;
    const __m256 vinv = _mm256_set1_ps(inv);
    i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 y0 = _mm256_mul_ps(_mm256_loadu_ps(out + i), vinv);
        __m256 y1 = _mm256_mul_ps(_mm256_loadu_ps(out + i + 8), vinv);
        _mm256_storeu_ps(out + i, y0);
        _mm256_storeu_ps(out + i + 8, y1);
    }
    for (; i + 8 <= n; i += 8) {
        __m256 y = _mm256_mul_ps(_mm256_loadu_ps(out + i), vinv);
        _mm256_storeu_ps(out + i, y);
    }
    for (; i < n; ++i) {
        out[i] *= inv;
    }
}

}  // namespace highway_backport
