// ARM64 NEON kernels (needs the dot-product extension, present on Apple M1 and later).
//
// All ternary kernels turn codes into int8 vectors and contract them with int8 activations
// using SDOT (vdotq_s32), so they differ only in how the codes are unpacked.

#include "kernels.hpp"

#if defined(TERN_HAVE_NEON)

#include <arm_neon.h>

namespace tern {
namespace {

inline float h2f(uint16_t h) {
    __fp16 f;
    std::memcpy(&f, &h, sizeof(f));
    return static_cast<float>(f);
}

// ------------------------------------------------------------------ TQ2

inline int32_t tq2_block(const uint8_t* blk, const int8_t* xq) {
    const uint8x16_t m3 = vdupq_n_u8(3);
    int32x4_t acc0 = vdupq_n_s32(0);
    int32x4_t acc1 = vdupq_n_s32(0);
    for (size_t h = 0; h < 2; ++h) {
        const uint8x16_t b0 = vld1q_u8(blk + h * 32);
        const uint8x16_t b1 = vld1q_u8(blk + h * 32 + 16);
        const int8_t* xh = xq + h * 128;
        const int8x16_t q00 = vreinterpretq_s8_u8(vandq_u8(b0, m3));
        const int8x16_t q01 = vreinterpretq_s8_u8(vandq_u8(b1, m3));
        const int8x16_t q10 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(b0, 2), m3));
        const int8x16_t q11 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(b1, 2), m3));
        const int8x16_t q20 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(b0, 4), m3));
        const int8x16_t q21 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(b1, 4), m3));
        const int8x16_t q30 = vreinterpretq_s8_u8(vshrq_n_u8(b0, 6));
        const int8x16_t q31 = vreinterpretq_s8_u8(vshrq_n_u8(b1, 6));
        acc0 = vdotq_s32(acc0, q00, vld1q_s8(xh + 0));
        acc1 = vdotq_s32(acc1, q01, vld1q_s8(xh + 16));
        acc0 = vdotq_s32(acc0, q10, vld1q_s8(xh + 32));
        acc1 = vdotq_s32(acc1, q11, vld1q_s8(xh + 48));
        acc0 = vdotq_s32(acc0, q20, vld1q_s8(xh + 64));
        acc1 = vdotq_s32(acc1, q21, vld1q_s8(xh + 80));
        acc0 = vdotq_s32(acc0, q30, vld1q_s8(xh + 96));
        acc1 = vdotq_s32(acc1, q31, vld1q_s8(xh + 112));
    }
    return vaddvq_s32(vaddq_s32(acc0, acc1));
}

// ------------------------------------------------------------------ TQ1

// Trit k of each byte: multiply by 3^k modulo 256, then take the top base-3 digit with
// (m + m/2) / 2 >> 6, the same shift-and-add trick llama.cpp uses for TQ1_0 on NEON.
inline int8x16_t tq1_digit(uint8x16_t q, uint8x16_t pow3) {
    const uint8x16_t m = vmulq_u8(q, pow3);
    return vreinterpretq_s8_u8(vshrq_n_u8(vhaddq_u8(m, vshrq_n_u8(m, 1)), 6));
}

inline int32_t tq1_block(const uint8_t* blk, const int8_t* xq) {
    static const uint8_t kPowC[16] = {1, 1, 1, 1, 3, 3, 3, 3, 9, 9, 9, 9, 27, 27, 27, 27};
    const uint8x16_t p0 = vdupq_n_u8(1);
    const uint8x16_t p1 = vdupq_n_u8(3);
    const uint8x16_t p2 = vdupq_n_u8(9);
    const uint8x16_t p3 = vdupq_n_u8(27);
    const uint8x16_t p4 = vdupq_n_u8(81);
    int32x4_t acc0 = vdupq_n_s32(0);
    int32x4_t acc1 = vdupq_n_s32(0);
    const uint8x16_t a0 = vld1q_u8(blk);
    const uint8x16_t a1 = vld1q_u8(blk + 16);
    acc0 = vdotq_s32(acc0, tq1_digit(a0, p0), vld1q_s8(xq + 0));
    acc1 = vdotq_s32(acc1, tq1_digit(a1, p0), vld1q_s8(xq + 16));
    acc0 = vdotq_s32(acc0, tq1_digit(a0, p1), vld1q_s8(xq + 32));
    acc1 = vdotq_s32(acc1, tq1_digit(a1, p1), vld1q_s8(xq + 48));
    acc0 = vdotq_s32(acc0, tq1_digit(a0, p2), vld1q_s8(xq + 64));
    acc1 = vdotq_s32(acc1, tq1_digit(a1, p2), vld1q_s8(xq + 80));
    acc0 = vdotq_s32(acc0, tq1_digit(a0, p3), vld1q_s8(xq + 96));
    acc1 = vdotq_s32(acc1, tq1_digit(a1, p3), vld1q_s8(xq + 112));
    acc0 = vdotq_s32(acc0, tq1_digit(a0, p4), vld1q_s8(xq + 128));
    acc1 = vdotq_s32(acc1, tq1_digit(a1, p4), vld1q_s8(xq + 144));
    const uint8x16_t b = vld1q_u8(blk + 32);
    acc0 = vdotq_s32(acc0, tq1_digit(b, p0), vld1q_s8(xq + 160));
    acc1 = vdotq_s32(acc1, tq1_digit(b, p1), vld1q_s8(xq + 176));
    acc0 = vdotq_s32(acc0, tq1_digit(b, p2), vld1q_s8(xq + 192));
    acc1 = vdotq_s32(acc1, tq1_digit(b, p3), vld1q_s8(xq + 208));
    acc0 = vdotq_s32(acc0, tq1_digit(b, p4), vld1q_s8(xq + 224));
    const uint8x16_t c = vreinterpretq_u8_u32(vdupq_n_u32(load_u32(blk + 48)));
    acc1 = vdotq_s32(acc1, tq1_digit(c, vld1q_u8(kPowC)), vld1q_s8(xq + 240));
    return vaddvq_s32(vaddq_s32(acc0, acc1));
}

// ------------------------------------------------------------------ BITCOS

// NEON has no bit-deposit instruction (pdep), so the compacted sign bits must be moved to
// the lanes of the present weights some other way. For 32 lanes with presence word P and
// the next 32 sign bits S:
//   pm   = byte mask of P                       (broadcast, TBL, CMTST)
//   sb   = byte mask of S, lane j = sign bit j  (same three steps)
//   rank = number of present lanes before lane i (2 KB table per presence byte + prefix)
//   nm   = TBL2(sb, rank) & pm                  (lane i takes sign bit rank[i])
//   w    = nm | (pm & 1)                        (+1, -1 or 0 as int8)
struct Bits32 {
    uint8x16_t lo;
    uint8x16_t hi;
};

const uint8_t kIdxLo[16] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1};
const uint8_t kIdxHi[16] = {2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3};
const uint8_t kBitSel[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};

inline Bits32 expand_bits32(uint32_t bits, uint8x16_t idx_lo, uint8x16_t idx_hi,
                            uint8x16_t bitsel) {
    const uint8x16_t v = vreinterpretq_u8_u32(vdupq_n_u32(bits));
    return {vtstq_u8(vqtbl1q_u8(v, idx_lo), bitsel), vtstq_u8(vqtbl1q_u8(v, idx_hi), bitsel)};
}

// Per-byte popcounts of a 32-bit word (SWAR), one count per byte.
inline uint32_t byte_counts(uint32_t p) {
    uint32_t c = p - ((p >> 1) & 0x55555555u);
    c = (c & 0x33333333u) + ((c >> 2) & 0x33333333u);
    return (c + (c >> 4)) & 0x0F0F0F0Fu;
}

template <bool kUsePdepTable>
inline int32_t bitcos_block(const uint8_t* bm, const uint8_t* signs, size_t& cursor,
                            const int8_t* xq, const ScatterTables& t) {
    const uint8x16_t idx_lo = vld1q_u8(kIdxLo);
    const uint8x16_t idx_hi = vld1q_u8(kIdxHi);
    const uint8x16_t bitsel = vld1q_u8(kBitSel);
    const uint8x16_t one = vdupq_n_u8(1);
    int32x4_t acc0 = vdupq_n_s32(0);
    int32x4_t acc1 = vdupq_n_s32(0);
    for (size_t s = 0; s < 8; ++s) {
        const uint32_t p = load_u32(bm + s * 4);
        const uint32_t sbits = static_cast<uint32_t>(load_u64(signs + (cursor >> 3)) >> (cursor & 7));
        const uint32_t c = byte_counts(p);
        cursor += (c * 0x01010101u) >> 24;
        const Bits32 pm = expand_bits32(p, idx_lo, idx_hi, bitsel);
        Bits32 nm{};
        if constexpr (kUsePdepTable) {
            uint32_t rest = sbits;
            uint32_t neg = 0;
            for (unsigned k = 0; k < 4; ++k) {
                const uint32_t pb = (p >> (8 * k)) & 0xFFu;
                neg |= static_cast<uint32_t>(t.pdep[pb][rest & 0xFFu]) << (8 * k);
                rest >>= (c >> (8 * k)) & 0xFFu;
            }
            nm = expand_bits32(neg, idx_lo, idx_hi, bitsel);
        } else {
            const uint32_t excl = (c << 8) * 0x01010101u;
            const uint8x16_t off = vreinterpretq_u8_u32(vdupq_n_u32(excl));
            const uint8x16_t r_lo = vaddq_u8(
                vcombine_u8(vld1_u8(t.rank[p & 0xFFu]), vld1_u8(t.rank[(p >> 8) & 0xFFu])),
                vqtbl1q_u8(off, idx_lo));
            const uint8x16_t r_hi = vaddq_u8(
                vcombine_u8(vld1_u8(t.rank[(p >> 16) & 0xFFu]), vld1_u8(t.rank[p >> 24])),
                vqtbl1q_u8(off, idx_hi));
            const Bits32 sb = expand_bits32(sbits, idx_lo, idx_hi, bitsel);
            const uint8x16x2_t tab = {{sb.lo, sb.hi}};
            nm = {vandq_u8(vqtbl2q_u8(tab, r_lo), pm.lo), vandq_u8(vqtbl2q_u8(tab, r_hi), pm.hi)};
        }
        const int8x16_t w_lo = vreinterpretq_s8_u8(vorrq_u8(nm.lo, vandq_u8(pm.lo, one)));
        const int8x16_t w_hi = vreinterpretq_s8_u8(vorrq_u8(nm.hi, vandq_u8(pm.hi, one)));
        acc0 = vdotq_s32(acc0, w_lo, vld1q_s8(xq + s * 32));
        acc1 = vdotq_s32(acc1, w_hi, vld1q_s8(xq + s * 32 + 16));
    }
    return vaddvq_s32(vaddq_s32(acc0, acc1));
}

template <bool kUsePdepTable>
void gemv_bitcos_impl(const BitcosMatrix& m, const ActQ8K& x, float* y, size_t r0, size_t r1) {
    const size_t nb = m.cols / kQK;
    const ScatterTables& t = scatter_tables();
    for (size_t r = r0; r < r1; ++r) {
        const uint8_t* row = m.data.data() + m.row_offset[r];
        const uint8_t* bitmap = row + nb * 2;
        const uint8_t* signs = bitmap + nb * kBitmapBytes;
        size_t cursor = 0;
        float sum = 0.0f;
        for (size_t b = 0; b < nb; ++b) {
            const int32_t isum = bitcos_block<kUsePdepTable>(bitmap + b * kBitmapBytes, signs,
                                                             cursor, x.q.data() + b * kQK, t);
            sum += block_term(h2f(load_u16(row + b * 2)), x.d[b], isum);
        }
        y[r] = sum;
    }
}

// Gather design: for presence byte b of a 32-lane step, slot k (k < popcount) holds the
// activation at the k-th present position, so its sign is simply bit excl[b] + k of the
// compacted stream. Empty slots gather index 0x80+, which TBL turns into 0.
const uint8_t kSlotBase[16] = {0, 0, 0, 0, 0, 0, 0, 0, 8, 8, 8, 8, 8, 8, 8, 8};
const uint8_t kIota[16] = {0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7};

inline int32_t bitcos_gather_block(const uint8_t* bm, const uint8_t* signs, size_t& cursor,
                                   const int8_t* xq, const ScatterTables& t) {
    const uint8x16_t idx_lo = vld1q_u8(kIdxLo);
    const uint8x16_t idx_hi = vld1q_u8(kIdxHi);
    const uint8x16_t bitsel = vld1q_u8(kBitSel);
    const uint8x16_t base_lo = vld1q_u8(kSlotBase);
    const uint8x16_t base_hi = vaddq_u8(base_lo, vdupq_n_u8(16));
    const uint8x16_t iota = vld1q_u8(kIota);
    const uint8x16_t one = vdupq_n_u8(1);
    int32x4_t acc0 = vdupq_n_s32(0);
    int32x4_t acc1 = vdupq_n_s32(0);
    for (size_t s = 0; s < 8; ++s) {
        const uint32_t p = load_u32(bm + s * 4);
        const uint32_t sbits = static_cast<uint32_t>(load_u64(signs + (cursor >> 3)) >> (cursor & 7));
        const uint32_t c = byte_counts(p);
        cursor += (c * 0x01010101u) >> 24;
        const uint32_t excl = (c << 8) * 0x01010101u;
        const uint8x16_t g_lo = vaddq_u8(
            vcombine_u8(vld1_u8(t.pos[p & 0xFFu]), vld1_u8(t.pos[(p >> 8) & 0xFFu])), base_lo);
        const uint8x16_t g_hi = vaddq_u8(
            vcombine_u8(vld1_u8(t.pos[(p >> 16) & 0xFFu]), vld1_u8(t.pos[p >> 24])), base_hi);
        const int8x16x2_t xv = {{vld1q_s8(xq + s * 32), vld1q_s8(xq + s * 32 + 16)}};
        const int8x16_t x_lo = vqtbl2q_s8(xv, g_lo);
        const int8x16_t x_hi = vqtbl2q_s8(xv, g_hi);
        const uint8x16_t off = vreinterpretq_u8_u32(vdupq_n_u32(excl));
        const uint8x16_t si_lo = vaddq_u8(vqtbl1q_u8(off, idx_lo), iota);
        const uint8x16_t si_hi = vaddq_u8(vqtbl1q_u8(off, idx_hi), iota);
        const Bits32 sb = expand_bits32(sbits, idx_lo, idx_hi, bitsel);
        const uint8x16x2_t tab = {{sb.lo, sb.hi}};
        const int8x16_t w_lo = vreinterpretq_s8_u8(vorrq_u8(vqtbl2q_u8(tab, si_lo), one));
        const int8x16_t w_hi = vreinterpretq_s8_u8(vorrq_u8(vqtbl2q_u8(tab, si_hi), one));
        acc0 = vdotq_s32(acc0, w_lo, x_lo);
        acc1 = vdotq_s32(acc1, w_hi, x_hi);
    }
    return vaddvq_s32(vaddq_s32(acc0, acc1));
}

}  // namespace

void gemv_bitcos_neon_gather(const BitcosMatrix& m, const ActQ8K& x, float* y, size_t r0,
                             size_t r1) {
    const size_t nb = m.cols / kQK;
    const ScatterTables& t = scatter_tables();
    for (size_t r = r0; r < r1; ++r) {
        const uint8_t* row = m.data.data() + m.row_offset[r];
        const uint8_t* bitmap = row + nb * 2;
        const uint8_t* signs = bitmap + nb * kBitmapBytes;
        size_t cursor = 0;
        float sum = 0.0f;
        for (size_t b = 0; b < nb; ++b) {
            const int32_t isum = bitcos_gather_block(bitmap + b * kBitmapBytes, signs, cursor,
                                                     x.q.data() + b * kQK, t);
            sum += block_term(h2f(load_u16(row + b * 2)), x.d[b], isum);
        }
        y[r] = sum;
    }
}

void gemv_tq2_neon(const Tq2Matrix& m, const ActQ8K& x, float* y, size_t r0, size_t r1) {
    const size_t nb = m.cols / kQK;
    for (size_t r = r0; r < r1; ++r) {
        float sum = 0.0f;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = m.data.data() + (r * nb + b) * kTq2Bytes;
            const int32_t isum = tq2_block(blk, x.q.data() + b * kQK) - x.bsum[b];
            sum += block_term(h2f(load_u16(blk + 64)), x.d[b], isum);
        }
        y[r] = sum;
    }
}

void gemv_tq1_neon(const Tq1Matrix& m, const ActQ8K& x, float* y, size_t r0, size_t r1) {
    const size_t nb = m.cols / kQK;
    for (size_t r = r0; r < r1; ++r) {
        float sum = 0.0f;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = m.data.data() + (r * nb + b) * kTq1Bytes;
            const int32_t isum = tq1_block(blk, x.q.data() + b * kQK) - x.bsum[b];
            sum += block_term(h2f(load_u16(blk + 52)), x.d[b], isum);
        }
        y[r] = sum;
    }
}

void gemv_bitcos_neon(const BitcosMatrix& m, const ActQ8K& x, float* y, size_t r0, size_t r1) {
    gemv_bitcos_impl<false>(m, x, y, r0, r1);
}

void gemv_bitcos_neon_pdeplut(const BitcosMatrix& m, const ActQ8K& x, float* y, size_t r0,
                              size_t r1) {
    gemv_bitcos_impl<true>(m, x, y, r0, r1);
}

// Q4_0 x Q8_0 in the llama.cpp style: two blocks per step, float accumulation in vectors.
// The summation order differs from the scalar kernel, so tests compare with a tolerance.
void gemv_q4_0_neon(const Q40Matrix& m, const ActQ8_0& x, float* y, size_t r0, size_t r1) {
    const size_t nb = m.cols / kQ40;
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    const int8x16_t s8 = vdupq_n_s8(8);
    for (size_t r = r0; r < r1; ++r) {
        float32x4_t sum0 = vdupq_n_f32(0.0f);
        float32x4_t sum1 = vdupq_n_f32(0.0f);
        const uint8_t* rowp = m.data.data() + r * nb * kQ40Bytes;
        size_t b = 0;
        for (; b + 2 <= nb; b += 2) {
            const uint8_t* b0 = rowp + b * kQ40Bytes;
            const uint8_t* b1 = b0 + kQ40Bytes;
            const uint8x16_t v0 = vld1q_u8(b0 + 2);
            const uint8x16_t v1 = vld1q_u8(b1 + 2);
            const int8_t* x0 = x.q.data() + b * kQ40;
            const int8_t* x1 = x0 + kQ40;
            const int8x16_t l0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v0, m4)), s8);
            const int8x16_t h0 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(v0, 4)), s8);
            const int8x16_t l1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v1, m4)), s8);
            const int8x16_t h1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(v1, 4)), s8);
            const int32x4_t p0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), l0, vld1q_s8(x0)), h0,
                                           vld1q_s8(x0 + 16));
            const int32x4_t p1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), l1, vld1q_s8(x1)), h1,
                                           vld1q_s8(x1 + 16));
            sum0 = vmlaq_n_f32(sum0, vcvtq_f32_s32(p0), h2f(load_u16(b0)) * x.d[b]);
            sum1 = vmlaq_n_f32(sum1, vcvtq_f32_s32(p1), h2f(load_u16(b1)) * x.d[b + 1]);
        }
        float tail = 0.0f;
        for (; b < nb; ++b) {
            const uint8_t* blk = rowp + b * kQ40Bytes;
            const int8_t* xq = x.q.data() + b * kQ40;
            int32_t isum = 0;
            for (size_t j = 0; j < 16; ++j) {
                isum += ((blk[2 + j] & 0x0F) - 8) * xq[j] + ((blk[2 + j] >> 4) - 8) * xq[j + 16];
            }
            tail += block_term(h2f(load_u16(blk)), x.d[b], isum);
        }
        y[r] = vaddvq_f32(vaddq_f32(sum0, sum1)) + tail;
    }
}

}  // namespace tern

#endif  // TERN_HAVE_NEON
