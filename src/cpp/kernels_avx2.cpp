// x86-64 AVX2 kernels, for comparison with the paper's platform. Built only with -mavx2 -mbmi2.
// They are checked locally under Rosetta 2 and timed on a Colab CPU; this Mac cannot time them.
//
// AVX2 has no int8 x int8 dot product, so the ternary kernels use the usual
// maddubs (unsigned x signed bytes) and, for signed weights, the sign_epi8 trick.

#include "kernels.hpp"

#if defined(TERN_HAVE_AVX2)

#include <immintrin.h>

namespace tern {
namespace {

inline int32_t hsum_i32(__m256i v) {
    const __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    const __m128i t = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    const __m128i u = _mm_add_epi32(t, _mm_shuffle_epi32(t, 0xB1));
    return _mm_cvtsi128_si32(u);
}

inline float hsum_f32(__m256 v) {
    const __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    const __m128 t = _mm_add_ps(s, _mm_movehl_ps(s, s));
    const __m128 u = _mm_add_ss(t, _mm_shuffle_ps(t, t, 0x55));
    return _mm_cvtss_f32(u);
}

// Unsigned bytes times signed bytes, summed into eight int32 lanes.
inline __m256i dot_u8_s8(__m256i u, __m256i s) {
    return _mm256_madd_epi16(_mm256_maddubs_epi16(u, s), _mm256_set1_epi16(1));
}

// ------------------------------------------------------------------ TQ2

inline int32_t tq2_block(const uint8_t* blk, const int8_t* xq) {
    const __m256i m3 = _mm256_set1_epi8(3);
    __m256i acc = _mm256_setzero_si256();
    for (size_t h = 0; h < 2; ++h) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + h * 32));
        const int8_t* xh = xq + h * 128;
        const __m256i q0 = _mm256_and_si256(v, m3);
        const __m256i q1 = _mm256_and_si256(_mm256_srli_epi16(v, 2), m3);
        const __m256i q2 = _mm256_and_si256(_mm256_srli_epi16(v, 4), m3);
        const __m256i q3 = _mm256_and_si256(_mm256_srli_epi16(v, 6), m3);
        acc = _mm256_add_epi32(acc, dot_u8_s8(q0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xh))));
        acc = _mm256_add_epi32(acc, dot_u8_s8(q1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xh + 32))));
        acc = _mm256_add_epi32(acc, dot_u8_s8(q2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xh + 64))));
        acc = _mm256_add_epi32(acc, dot_u8_s8(q3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xh + 96))));
    }
    return hsum_i32(acc);
}

// ------------------------------------------------------------------ TQ1

// (q * c) mod 256 per byte; c holds one 16-bit multiplier per pair of bytes.
inline __m256i mul_u8(__m256i q, __m256i c) {
    const __m256i lo = _mm256_and_si256(_mm256_mullo_epi16(q, c), _mm256_set1_epi16(0x00FF));
    const __m256i hi = _mm256_slli_epi16(_mm256_mullo_epi16(_mm256_srli_epi16(q, 8), c), 8);
    return _mm256_or_si256(lo, hi);
}

// Top base-3 digit of each byte: (m * 3) >> 8, computed in 16-bit lanes.
inline __m256i top_digit(__m256i m) {
    const __m256i three = _mm256_set1_epi16(3);
    const __m256i lo = _mm256_srli_epi16(
        _mm256_mullo_epi16(_mm256_and_si256(m, _mm256_set1_epi16(0x00FF)), three), 8);
    const __m256i hi = _mm256_srli_epi16(_mm256_mullo_epi16(_mm256_srli_epi16(m, 8), three), 8);
    return _mm256_or_si256(lo, _mm256_slli_epi16(hi, 8));
}

inline int32_t tq1_block(const uint8_t* blk, const int8_t* xq) {
    auto x = [&](size_t off) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + off)); };
    __m256i acc = _mm256_setzero_si256();
    const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk));
    static const int16_t kPow[5] = {1, 3, 9, 27, 81};
    for (size_t k = 0; k < 5; ++k) {
        const __m256i t = top_digit(mul_u8(a, _mm256_set1_epi16(kPow[k])));
        acc = _mm256_add_epi32(acc, dot_u8_s8(t, x(k * 32)));
    }
    // 16 bytes of segment B: two trit positions per 256-bit vector.
    const __m256i b = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 32)));
    const __m256i c01 = _mm256_setr_epi16(1, 1, 1, 1, 1, 1, 1, 1, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i c23 = _mm256_setr_epi16(9, 9, 9, 9, 9, 9, 9, 9, 27, 27, 27, 27, 27, 27, 27, 27);
    acc = _mm256_add_epi32(acc, dot_u8_s8(top_digit(mul_u8(b, c01)), x(160)));
    acc = _mm256_add_epi32(acc, dot_u8_s8(top_digit(mul_u8(b, c23)), x(192)));
    // Last trit of segment B (low half) and the four 4-trit bytes (high half).
    const __m128i qh = _mm_set1_epi32(static_cast<int>(load_u32(blk + 48)));
    const __m256i last = _mm256_set_m128i(qh, _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 32)));
    const __m256i c4 = _mm256_setr_epi16(81, 81, 81, 81, 81, 81, 81, 81, 1, 1, 3, 3, 9, 9, 27, 27);
    acc = _mm256_add_epi32(acc, dot_u8_s8(top_digit(mul_u8(last, c4)), x(224)));
    return hsum_i32(acc);
}

// ------------------------------------------------------------------ BITCOS

inline __m256i expand_bits32(uint32_t bits) {
    const __m256i idx = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
                                         2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i sel = _mm256_setr_epi8(1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128,
                                         1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128);
    const __m256i v = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(bits)), idx);
    return _mm256_cmpeq_epi8(_mm256_and_si256(v, sel), sel);
}

inline int32_t bitcos_block(const uint8_t* bm, const uint8_t* signs, size_t& cursor, const int8_t* xq) {
    const __m256i one = _mm256_set1_epi8(1);
    __m256i acc = _mm256_setzero_si256();
    for (size_t s = 0; s < 8; ++s) {
        const uint32_t p = load_u32(bm + s * 4);
        const uint32_t sbits = static_cast<uint32_t>(load_u64(signs + (cursor >> 3)) >> (cursor & 7));
        const uint32_t neg = _pdep_u32(sbits, p);
        cursor += static_cast<size_t>(_mm_popcnt_u32(p));
        const __m256i pm = expand_bits32(p);
        const __m256i nm = expand_bits32(neg);
        const __m256i w = _mm256_or_si256(nm, _mm256_and_si256(pm, one));
        const __m256i xs = _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + s * 32)), w);
        acc = _mm256_add_epi32(acc, dot_u8_s8(one, xs));
    }
    return hsum_i32(acc);
}

}  // namespace

void gemv_tq2_avx2(const Tq2Matrix& m, const ActQ8K& x, float* y, size_t r0, size_t r1) {
    const size_t nb = m.cols / kQK;
    for (size_t r = r0; r < r1; ++r) {
        float sum = 0.0f;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = m.data.data() + (r * nb + b) * kTq2Bytes;
            const int32_t isum = tq2_block(blk, x.q.data() + b * kQK) - x.bsum[b];
            sum += block_term(fp16_to_fp32(load_u16(blk + 64)), x.d[b], isum);
        }
        y[r] = sum;
    }
}

void gemv_tq1_avx2(const Tq1Matrix& m, const ActQ8K& x, float* y, size_t r0, size_t r1) {
    const size_t nb = m.cols / kQK;
    for (size_t r = r0; r < r1; ++r) {
        float sum = 0.0f;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = m.data.data() + (r * nb + b) * kTq1Bytes;
            const int32_t isum = tq1_block(blk, x.q.data() + b * kQK) - x.bsum[b];
            sum += block_term(fp16_to_fp32(load_u16(blk + 52)), x.d[b], isum);
        }
        y[r] = sum;
    }
}

void gemv_bitcos_avx2(const BitcosMatrix& m, const ActQ8K& x, float* y, size_t r0, size_t r1) {
    const size_t nb = m.cols / kQK;
    for (size_t r = r0; r < r1; ++r) {
        const uint8_t* row = m.data.data() + m.row_offset[r];
        const uint8_t* bitmap = row + nb * 2;
        const uint8_t* signs = bitmap + nb * kBitmapBytes;
        size_t cursor = 0;
        float sum = 0.0f;
        for (size_t b = 0; b < nb; ++b) {
            const int32_t isum = bitcos_block(bitmap + b * kBitmapBytes, signs, cursor, x.q.data() + b * kQK);
            sum += block_term(fp16_to_fp32(load_u16(row + b * 2)), x.d[b], isum);
        }
        y[r] = sum;
    }
}

void gemv_q4_0_avx2(const Q40Matrix& m, const ActQ8_0& x, float* y, size_t r0, size_t r1) {
    const size_t nb = m.cols / kQ40;
    const __m128i m4 = _mm_set1_epi8(0x0F);
    const __m256i eight = _mm256_set1_epi8(8);
    for (size_t r = r0; r < r1; ++r) {
        __m256 sum = _mm256_setzero_ps();
        const uint8_t* rowp = m.data.data() + r * nb * kQ40Bytes;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = rowp + b * kQ40Bytes;
            const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2));
            const __m256i q = _mm256_sub_epi8(
                _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(v, 4), m4), _mm_and_si128(v, m4)), eight);
            const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x.q.data() + b * kQ40));
            const __m256i p = _mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_sign_epi8(q, q), _mm256_sign_epi8(xv, q)), _mm256_set1_epi16(1));
            const float d = _cvtsh_ss(load_u16(blk)) * x.d[b];
            sum = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(d), sum);
        }
        y[r] = hsum_f32(sum);
    }
}

}  // namespace tern

#endif  // TERN_HAVE_AVX2
